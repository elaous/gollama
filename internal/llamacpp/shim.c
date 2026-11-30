//go:build llamacpp

#include "shim.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llama.h"

struct gl_engine {
    struct llama_model *model;
    struct llama_context *ctx;
    const struct llama_vocab *vocab;
    int n_ctx;
    int n_batch;
    uintptr_t cb_handle;
};

static void set_err(char *err, int errlen, const char *msg) {
    if (err && errlen > 0) snprintf(err, errlen, "%s", msg);
}

static bool abort_cb(void *data) {
    uintptr_t h = ((gl_engine *)data)->cb_handle;
    return h != 0 && goAbortCheck(h) != 0;
}

static void quiet_log(enum ggml_log_level level, const char *text, void *user) {
    (void)level; (void)text; (void)user;
}

gl_engine *gl_open(const char *model_path, int n_ctx, int n_threads, int embeddings, char *err, int errlen) {
        struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        set_err(err, errlen, "cannot load model");
        return NULL;
    }
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx < 512 ? n_ctx : 512;
    cp.n_ubatch = cp.n_batch;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.embeddings = embeddings ? true : false;
    if (embeddings) {
        cp.n_batch = n_ctx;
        cp.n_ubatch = n_ctx;
    }
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        set_err(err, errlen, "cannot create context");
        return NULL;
    }
    gl_engine *e = calloc(1, sizeof *e);
    e->model = model;
    e->ctx = ctx;
    e->vocab = llama_model_get_vocab(model);
    e->n_ctx = (int)llama_n_ctx(ctx);
    e->n_batch = (int)cp.n_batch;
    llama_set_abort_callback(ctx, abort_cb, e);
    return e;
}

void gl_backend_once(void) {
    llama_log_set(quiet_log, NULL);
    llama_backend_init();
}

void gl_close(gl_engine *e) {
    if (!e) return;
    llama_free(e->ctx);
    llama_model_free(e->model);
    free(e);
}

int gl_n_embd(const gl_engine *e) {
    return llama_model_n_embd(e->model);
}

static char *render_prompt(gl_engine *e, const char **roles, const char **contents, int n) {
    struct llama_chat_message *msgs = calloc(n, sizeof *msgs);
    size_t chars = 0;
    for (int i = 0; i < n; i++) {
        msgs[i].role = roles[i];
        msgs[i].content = contents[i];
        chars += strlen(contents[i]) + strlen(roles[i]);
    }
    const char *tmpl = llama_model_chat_template(e->model, NULL);
    if (!tmpl) tmpl = "chatml";
    int cap = (int)(chars * 2 + 1024);
    char *buf = malloc(cap);
    int len = llama_chat_apply_template(tmpl, msgs, n, true, buf, cap);
    if (len < 0) {
        tmpl = "chatml";
        len = llama_chat_apply_template(tmpl, msgs, n, true, buf, cap);
    }
    if (len >= cap) {
        free(buf);
        cap = len + 1;
        buf = malloc(cap);
        len = llama_chat_apply_template(tmpl, msgs, n, true, buf, cap);
    }
    free(msgs);
    if (len < 0) {
        free(buf);
        return NULL;
    }
    buf[len] = 0;
    return buf;
}

static struct llama_sampler *make_sampler(float temperature) {
    struct llama_sampler *s = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(s, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(s, llama_sampler_init_top_p(0.95f, 1));
        llama_sampler_chain_add(s, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(s, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
    return s;
}

static int decode_tokens(gl_engine *e, llama_token *toks, int n) {
    for (int i = 0; i < n; i += e->n_batch) {
        int take = n - i < e->n_batch ? n - i : e->n_batch;
        int rc = llama_decode(e->ctx, llama_batch_get_one(toks + i, take));
        if (rc != 0) return rc;
    }
    return 0;
}

static int gl_chat_impl(gl_engine *e, const char **roles, const char **contents, int n_msgs, int max_tokens,
            float temperature, uintptr_t cb_handle, int *n_prompt, int *n_gen, char *err, int errlen) {
    char *prompt = render_prompt(e, roles, contents, n_msgs);
    if (!prompt) {
        set_err(err, errlen, "chat template failed");
        return -1;
    }
    int plen = (int)strlen(prompt);
    int cap = plen + 64;
    llama_token *toks = malloc(sizeof *toks * cap);
    int nt = llama_tokenize(e->vocab, prompt, plen, toks, cap, true, true);
    if (nt < 0) {
        cap = -nt;
        toks = realloc(toks, sizeof *toks * cap);
        nt = llama_tokenize(e->vocab, prompt, plen, toks, cap, true, true);
    }
    free(prompt);
    if (nt <= 0) {
        free(toks);
        set_err(err, errlen, "tokenize failed");
        return -1;
    }
    llama_token bos = llama_vocab_bos(e->vocab);
    if (nt >= 2 && toks[0] == bos && toks[1] == bos) {
        memmove(toks, toks + 1, sizeof *toks * (nt - 1));
        nt--;
    }
    *n_prompt = nt;
    *n_gen = 0;
    e->cb_handle = cb_handle;
    if (nt + 1 >= e->n_ctx) {
        free(toks);
        set_err(err, errlen, "prompt exceeds context window");
        return GL_ERR_CONTEXT_FULL;
    }

    llama_memory_clear(llama_get_memory(e->ctx), true);
    int rc = 0;
    int drc = decode_tokens(e, toks, nt);
    free(toks);
    if (drc == 2) return GL_ERR_ABORTED;
    if (drc != 0) {
        set_err(err, errlen, "decode failed");
        return -1;
    }

    struct llama_sampler *smpl = make_sampler(temperature);
    int budget = e->n_ctx - nt;
    if (max_tokens > 0 && max_tokens < budget) budget = max_tokens;
    int finished = 0;
    for (int i = 0; i < budget; i++) {
        llama_token tok = llama_sampler_sample(smpl, e->ctx, -1);
        if (llama_vocab_is_eog(e->vocab, tok)) {
            finished = 1;
            break;
        }
        char piece[256];
        int pl = llama_token_to_piece(e->vocab, tok, piece, sizeof piece, 0, false);
        if (pl < 0) pl = 0;
        if (pl > 0 && goTokenCallback(cb_handle, piece, pl) != 0) {
            rc = GL_ERR_ABORTED;
            break;
        }
        (*n_gen)++;
        int step = llama_decode(e->ctx, llama_batch_get_one(&tok, 1));
        if (step == 2) {
            rc = GL_ERR_ABORTED;
            break;
        }
        if (step != 0) {
            set_err(err, errlen, "decode failed");
            rc = -1;
            break;
        }
    }
    llama_sampler_free(smpl);
    if (rc == 0 && !finished) rc = GL_TRUNCATED;
    return rc;
}

static int gl_embed_impl(gl_engine *e, const char *text, float *out, int dim, uintptr_t cb_handle, char *err, int errlen) {
    e->cb_handle = cb_handle;
    int len = (int)strlen(text);
    int cap = len + 64;
    llama_token *toks = malloc(sizeof *toks * cap);
    int nt = llama_tokenize(e->vocab, text, len, toks, cap, true, true);
    if (nt < 0) {
        cap = -nt;
        toks = realloc(toks, sizeof *toks * cap);
        nt = llama_tokenize(e->vocab, text, len, toks, cap, true, true);
    }
    if (nt <= 0) {
        free(toks);
        set_err(err, errlen, "tokenize failed");
        return -1;
    }
    if (nt > e->n_ctx) nt = e->n_ctx;
    llama_memory_clear(llama_get_memory(e->ctx), true);
    int rc = llama_decode(e->ctx, llama_batch_get_one(toks, nt));
    free(toks);
    if (rc == 2) return GL_ERR_ABORTED;
    if (rc != 0) {
        set_err(err, errlen, "decode failed");
        return -1;
    }
    const float *emb = llama_get_embeddings_seq(e->ctx, 0);
    if (!emb) emb = llama_get_embeddings_ith(e->ctx, -1);
    if (!emb) {
        set_err(err, errlen, "model produced no embeddings");
        return -1;
    }
    memcpy(out, emb, sizeof(float) * dim);
    return 0;
}

int gl_chat(gl_engine *e, const char **roles, const char **contents, int n_msgs, int max_tokens,
            float temperature, uintptr_t cb_handle, int *n_prompt, int *n_gen, char *err, int errlen) {
    int rc = gl_chat_impl(e, roles, contents, n_msgs, max_tokens, temperature, cb_handle, n_prompt, n_gen, err, errlen);
    e->cb_handle = 0;
    return rc;
}

int gl_embed(gl_engine *e, const char *text, float *out, int dim, uintptr_t cb_handle, char *err, int errlen) {
    int rc = gl_embed_impl(e, text, out, dim, cb_handle, err, errlen);
    e->cb_handle = 0;
    return rc;
}
