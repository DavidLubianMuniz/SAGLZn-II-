# Modelos en NNAF

Todos los modelos siguen el mismo contrato:

```python
forward(sample: dict) -> (bag_logit, patch_scores, bag_embed, patch_embed)
```

## CNN comun a todos los modelos

Todos los modelos comparten la misma CNN geometrica estilo MaSIF con
**polar binning**. En lugar de tratar los vertices como una secuencia 1D,
la CNN:

1. Usa **Gaussian kernels** aprendibles para proyectar las features de cada
   vertice en una rejilla polar de forma `(n_rhos, n_thetas)` segun la
   distancia geodesica (rho) y el angulo (theta) del vertice.
2. Evalua varias rotaciones angulares.
3. Toma el descriptor maximo sobre rotaciones para obtener invariancia
   rotacional, igual que `modern_masif`.
4. Aplica una cabeza CNN 2D o una cabeza MLP para obtener el embedding final.

Controlado por `rho_bins`, `theta_bins`, `max_rho` y `n_rotations` en la
configuracion del modelo.

## MILInstance

Modelo MIL basico. Los parches pasan por una CNN compartida y luego un MLP
clasifica cada parche. Un pooler agrega los scores en un score de bolsa.

**Config**: `model.name: mil_instance`

## MILSInstanceMLP

Igual que MILInstance pero con CNN separada: cada feature tiene su propia rama
CNN. La CNN devuelve primero embeddings con forma `(parche, caracteristica,
emb_dim)` y despues se concatenan antes del MLP de instancia.

**Config**: `model.name: mils_instance_mlp`

## MILFeatExpert

Cada feature tiene su propia rama CNN y su propio MLP experto. Una red de
compuertas (gate) aprende a ponderar los expertos. Es el equivalente en NNAF
del modelo `MILSFeatureExpertMLP` de `modern_masif`. Las features abstractas y
los productos pairwise estan desactivados por defecto porque son extensiones
experimentales, no parte de la ruta base de paridad.

**Config**: `model.name: mil_feat_expert`

### Feature mixing

1. **PairwiseFeatureInteractions**: anade productos x[i]*x[j] para i<j.
   Con 5 features, anade C(5,2)=10 terminos.

2. **AbstractFeatureMixer**: aprende K features abstractas como combinaciones
   lineales de las originales. Modos concat (F+K) o replace (K).

### Regularizacion

La perdida de regularizacion del abstract mixer se anade automaticamente:
- Entropia: mixing weights dispersos
- Diversidad: cada feature abstracta aprende patrones distintos
- Gate L1: compuertas cercanas a 0 o 1

## MILDSMIL

Agregacion por instancia critica. La instancia con mayor score es la "critica".
La representacion de bolsa se construye comparando todas las instancias con
ella mediante similaridad aprendida.

**Config**: `model.name: mil_dsmil`

## MILTransMIL

Transformer ligero para interaccion entre parches antes del pooling. Soporta
pooling por token CLS o por media.

**Config**: `model.name: mil_transmil`
