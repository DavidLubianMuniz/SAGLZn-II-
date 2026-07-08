# Utilities

Utilidades auxiliares que no forman parte del orquestador nuevo de
experimentos.

## `generate_sub_datasets.py`

Genera splits y subdatasets (`train.txt`, `val.txt`, `test.txt`, `Reduced`,
`Full`, etc.) a partir de un fichero maestro con todas las proteinas
disponibles. Es util para reproducir los splits que usan
`scripts/Train/train.py` y `scripts/Train/experiment.py`.

## Visualizacion historica

Las utilidades antiguas de visualizacion se mantienen solo cuando no han sido
reemplazadas por `ply-viewer`.
