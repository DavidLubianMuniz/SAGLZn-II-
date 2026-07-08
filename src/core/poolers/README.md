# `src/core/poolers/`

Implementaciones de poolers que agregan outputs o embeddings a nivel de parche
en una prediccion a nivel de bolsa/proteina.

Todos los poolers heredan de `BasePooler` y exponen:

```python
forward(input: Tensor, input_to_pool: Tensor | None = None, mode: PoolerMode = PoolerMode.DIRECT)
    -> tuple[Tensor, Tensor | None]
```

El segundo elemento son pesos de atencion cuando el pooler los expone
(`return_attention=True`), o `None` en otro caso.

## Modos

- `DIRECT` - agrega `input` directamente.
- `ATTENTION` - calcula pesos sobre `input`, pero los aplica a `input_to_pool`.

## Poolers disponibles

- `MaxPooler`
- `GMeanPooler`
- `LSEPooler`
- `AttentionPooler`
- `GraphAttentionPooler`
- `TopKPooler` - promedia los parches con mayor score; alternativa mas suave a
  `MaxPooler`. Soporta `topk_mode="fixed"` con `topk_k` absoluto y
  `topk_mode="ratio"` con `topk_ratio` por bolsa/proteina.

## Construccion

Los poolers se instancian con:

```python
from core.poolers.factory import build_pooler
```

Ejemplos de `TopKPooler`:

```python
TopKPooler(topk_mode="fixed", topk_k=20)
TopKPooler(topk_mode="ratio", topk_ratio=0.05, topk_min_k=1, topk_max_k=200)
```

El modo porcentual calcula `k_eff = ceil(topk_ratio * n_valid)` para cada bag,
respeta una mascara opcional de padding y despues aplica `topk_min_k`,
`topk_max_k` y el limite real de parches.

`Trainer` tambien reexporta `build_pooler` por compatibilidad, pero la factoria
canonica vive en `core.poolers.factory`.

Para anadir un pooler nuevo:

1. Crear una clase que herede de `BasePooler` con la firma de `forward` esperada.
2. Anadir un valor al enum `core.enums.Pooler`.
3. Anadir una rama en `core.poolers.factory.build_pooler(...)`.
