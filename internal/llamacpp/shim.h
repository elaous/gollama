#ifndef GOLLAMA_SHIM_H
#define GOLLAMA_SHIM_H

#include <stdint.h>

typedef struct gl_engine gl_engine;

gl_engine *gl_open(const char *model_path, int n_ctx, int n_threads, int embeddings, char *err, int errlen);
void gl_close(gl_engine *e);
int gl_n_embd(const gl_engine *e);

#define GL_ERR_CONTEXT_FULL (-2)
#define GL_ERR_ABORTED (-3)
#define GL_TRUNCATED 1

int gl_chat(gl_engine *e, const char **roles, const char **contents, int n_msgs, int max_tokens,
            float temperature, uintptr_t cb_handle, int *n_prompt, int *n_gen, char *err, int errlen);

int gl_embed(gl_engine *e, const char *text, float *out, int dim, uintptr_t cb_handle, char *err, int errlen);

int goTokenCallback(uintptr_t handle, char *piece, int len);
int goAbortCheck(uintptr_t handle);

#endif
