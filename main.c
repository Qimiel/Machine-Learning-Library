#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef uint16_t ui16;
typedef uint32_t ui32;
typedef uint64_t ui64;
typedef int16_t i16;
typedef int32_t i32;
typedef int64_t i64;
typedef float f32;
typedef bool b32;
typedef bool b8;

typedef struct{
    ui32 rows, cols;
    f32* data;
} matrix;


#define MAX(a, b) ((a)>= (b) ? (a) : (b))


matrix* mat_create(ui32 rows, ui32 cols);
matrix* mat_load();
b32 mat_copy(matrix* d, matrix* s);
void mat_clear(matrix* mat);
void mat_fill(matrix* mat, f32 x);
void mat_scale(matrix* mat, f32 scale);
b32 mat_sum(matrix* mat);
b32 mat_add(matrix* out, const matrix* a, const matrix* b);
b32 mat_sub(matrix* out, const matrix* a, const matrix* b);
b32 mat_mul(
        matrix* out, const matrix* a, const matrix* b,
        b8 zero, b8 transpose_a, b8 transpose_b);
b32 mat_relu(matrix* out, matrix* in);
b32 mat_softmax(matrix* out, const matrix* in);
b32 mat_cross_entropy(matrix* out, const matrix* p, const matrix* q);
b32 mat_relu_add_grad(matrix* out, const matrix* in);
b32 mat_softmax_add_grad(matrix* out, const matrix* softmax_out);
b32 mat_cross_entropy_add_grad(matrix* out, const matrix* p, const matrix* q);

typedef enum {
        MV_FLAG_NONE = 0,
        MV_FLAG_REQUIRES_GRAD = (1 << 0),
        MV_FLAG_PARAMETERS = (1 << 1),
        MV_FLAG_INPUT = (1 << 2),
        MV_FLAG_OUTPUT = (1 << 3),
        MV_FLAG_DESIRED_OUTPUT = (1 << 4),
        MV_FLAG_COST = (1 << 5),
}model_var_flags;

typedef enum{
    MV_OP_NULL = 0,
    MV_OP_CREATE,

    _MV_OP_UNARY_START,

    MV_OP_RELU,
    MV_OP_SOFTMAX,
    _MV_OP_BINARY_START,
    MV_OP_ADD,
    MV_OP_SUB,
    MV_OP_MATMUL,
    MV_OP_CROSS_ENTROPY,
}model_var_op;

#define MODEL_VAR_MAX_INPUTS 2
#define MV_NUM_INPUTS(op) ((op) < _MV_OP_UNARY_START ? 0 : ((op) < _MV_OP_UNARY_START ? 1 : 2))


typedef struct{
    ui32 index;
    ui32 flags;

    matrix* val;
    matrix* grad;

    model_var_op op;
    struct model_var* inputs[MODEL_VAR_MAX_INPUTS];
} model_var;

typedef struct{
	model_var** vars;
	ui32 size;
} model_program;

typedef struct{
	ui32 num_vars;

	matrix* input;
	matrix* output;
	matrix* desired_output;
	matrix* cost;

	model_program forward_prog;
	model_program cost_prog;
} model_context;

model_var* mv_create(model_context* model, ui32 rows, ui32 cols, ui32 flags, model_var_op op);
model_var* mv_relu(model_context* model, model_var* input, ui32 flags);
model_var* mv_softmax(model_context* model, model_var* input, ui32 flags);
model_var* mv_add(model_context* model, model_var* a, model_var* b, ui32 flags);
model_var* mv_sub(model_context* model, model_var* a, model_var* b, ui32 flags);
model_var* mv_matmul(model_context* model, model_var* a, model_var* b, ui32 flags);
model_var* mv_cross_entropy(model_context* model, model_var* p, model_var* q, ui32 flags);

void draw_mnist_digit(f32* data);


int main(){

	matrix* train_images = mat_load();
    printf("this program compiles"); 
	return 0;
}

matrix* mat_create(ui32 rows, ui32 cols){
    matrix* mat;
    mat->rows = rows;
    mat->cols = cols;
    mat->data = malloc(rows * cols * sizeof(f32));
    return mat;
}

b32 mat_copy(matrix* d, matrix* s){
    if(d->rows != s->rows || d->cols != s->cols){
        return false;
    }
    memcpy(d->data, s->data, sizeof(f32)*(ui64)d->rows * d->cols);
    return true;
}

void mat_clear(matrix* mat){
    memset(mat->data, 0, sizeof(f32) * (ui64)mat->rows * mat->cols);
}
void mat_fill(matrix* mat, f32 x){
    ui64 size = (ui64)mat->rows * mat->cols;
    for(int i = 0; i < size; i++){
        mat->data[i] = x;
    }
}
b32 mat_sum(matrix* mat){
    ui64 size = (ui64)mat->rows * mat->cols;
    f32 sum = 0.0f;
    for(int i = 0; i < size; i++)
        sum += mat->data[i];

}
void mat_scale(matrix* mat, f32 scale){
    ui64 size = (ui64)mat->rows * mat->cols;
    for(int i = 0; i < size; i++){
        mat->data[i] *= scale;
    }
} 
b32 mat_add(matrix* out, const matrix* a, const matrix* b){
    if(a->rows != b-> rows || a->cols != b->cols){
        return false;
    }
    ui64 size = (ui64)a->rows * a->cols;
    for(int i = 0; i < size; i++){
        out->data[i] = a->data[i] + b->data[i];
    }
}

b32 mat_sub(matrix* out, const matrix* a, const matrix* b){
    if(a->rows != b-> rows || a->cols != b->cols){
        return false;
    }
    ui64 size = (ui64)a->rows * a->cols;
    for(int i = 0; i < size; i++)
        out->data[i] = a->data[i] - b->data[i];

}

void _mat_mul_nn(matrix* out, const matrix* a, const matrix* b){
    for(ui64 i = 0; i < out->rows; i++){
        for(ui64 k = 0; k < a->cols; k++){
            for(ui64 j = 0; j < out->cols; j++){
                out->data[j + i* out->cols] += a->data[k + i* a->cols] * b->data[j + k* b->cols];
            }
        }
    }
}
void _mat_mul_nt(matrix* out, const matrix* a, const matrix* b){
    for(ui64 i = 0; i < out->rows; i++){
        for(ui64 k = 0; k < a->cols; k++){
            for(ui64 j = 0; j < out->cols; j++){
                out->data[j + i* out->cols] += a->data[k + i* a->cols] * b->data[k + j* b->cols];
            }
        }
    }
}
void _mat_mul_tn(matrix* out, const matrix* a, const matrix* b){
    for(ui64 k = 0; k < a->rows; k++){
        for(ui64 i = 0; i < out->rows; i++){
            for(ui64 j = 0; j < out->cols; j++){
                out->data[j + i* out->cols] += a->data[i + k* a->cols] * b->data[j + k* b->cols];
            }
        }
    }
}
void _mat_mul_tt(matrix* out, const matrix* a, const matrix* b){
    for(ui64 i = 0; i < out->rows; i++){
        for(ui64 j = 0; j < out->cols; j++){
            for(ui64 k = 0; k < a->cols; k++){
                out->data[j + i* out->cols] += a->data[i + k* a->cols] * b->data[k + j* b->cols];
            }
        }
    }
}


b32 mat_mul(matrix* out, const matrix* a, const matrix* b, b8 zero, b8 transpose_a, b8 transpose_b){
    ui32 a_rows = transpose_a ? a->cols : a->rows;
    ui32 a_cols = transpose_a ? a->rows : a->cols;
    ui32 b_rows = transpose_b ? b->cols : b->rows;
    ui32 b_cols = transpose_b ? b->rows : b->cols;

    if(a_cols != b_rows)
        return false;
    if(out->rows != a_rows || out->cols != b_cols)
        return false;
    if(zero)
        mat_clear(out);
    ui32 transpose = (transpose_a << 1) | transpose_b;
    switch (transpose){
        case 0b00: { _mat_mul_nn(out, a, b); } break;
        case 0b01: { _mat_mul_nt(out, a, b); } break;
        case 0b10: { _mat_mul_tn(out, a, b); } break;
        case 0b11: { _mat_mul_tt(out, a, b); } break;
    }
    return true;


}
b32 mat_relu(matrix* out, matrix* in){
    if(out->rows != in ->rows || out->cols != in->cols)
        return false;
    ui64 size = (ui64)out->rows * out->cols;
    for(ui64 i = 0; i < size; i++)
        out->data[i] = MAX(0, in->data[i]);
}

b32 mat_softmax(matrix* out, const matrix* in){
    if(out->rows != in ->rows || out->cols != in->cols)
        return false;
    ui64 size = (ui64)out->rows * out->cols;
    f32 ex = 0.0f;
    for(ui64 i = 0; i < size; i++)
        ex += (f32)exp(in->data[i]);
    for(ui64 j = 0; j < size; j++)
        out->data[j] = (f32)exp(in->data[j]) / ex;
    return true;
}


b32 mat_cross_entropy(matrix* out, const matrix* p, const matrix* q){
    if(p->rows != q->rows || p->cols != q->cols)
        return false;
    if(out->rows != p->rows || out->cols != out->cols)
        return false;
    ui64 size = (ui64)out->rows * out->cols;
    for(ui64 i = 0; i < size; i++)
        out->data[i] = p->data[i] == 0.0f ? 0.0f : p->data[i] * -(f32)log(q->data[i]);
    return true;
}

b32 mat_relu_add_grad(matrix* out, const matrix* in);
b32 mat_softmax_add_grad(matrix* out, const matrix* softmax_out);
b32 mat_cross_entropy_add_grad(matrix* out, const matrix* p, const matrix* q);


model_var* mv_create(model_context* model, ui32 rows, ui32 cols, ui32 flags, model_var_op op){

    model_var* out = (model_var*)malloc(sizeof(model_var*));
    out->index = model->num_vars++;
    out->flags = flags;
    out->op    = op;
    out->val = mat_create(rows,cols);
    if(flags & MV_FLAG_REQUIRES_GRAD)
        out->grad = mat_create(rows, cols);

    return out;


}
model_var* _mv_unary_impl(model_context* model, model_var* a, model_var* b,
        ui32 rows, ui32 cols, ui32 flags, model_var_op){
    if((a->flags & MV_FLAG_REQUIRES_GRAD) || (b->flags & MV_FLAG_REQUIRES_GRAD)){
        flags |= MV_FLAG_REQUIRES_GRAD;
    }
    model_var* out = mv_create(model, rows, cols, flags, op);
    out->inputs[0] = input;
    return out;
}
model_var* mv_relu(model_context* model, model_var* input, ui32 flags);
model_var* mv_softmax(model_context* model, model_var* input, ui32 flags);
model_var* mv_add(model_context* model, model_var* a, model_var* b, ui32 flags);
model_var* mv_sub(model_context* model, model_var* a, model_var* b, ui32 flags);
model_var* mv_matmul(model_context* model, model_var* a, model_var* b, ui32 flags);
model_var* mv_cross_entropy(model_context* model, model_var* p, model_var* q, ui32 flags);
