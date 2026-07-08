# Scripts de test y analisis

Aqui viven scripts para evaluar modelos ya entrenados y analizar logs.

Nota: el flujo de test todavia no esta totalmente unificado con
`scripts/Train/experiment.py`. De momento se mantiene
`MaSIF_site/base_site_test.py` con su `argparse`.

## Contenido

- `evaluate_logs.py`: analiza logs de TensorBoard de entrenamientos.
- `MaSIF_site/base_site_test.py`: flujo de test para modelos MaSIF-site.
- `MaSIF_site/visualize_vertex_predictions.py`: visualiza predicciones a nivel
  de vertice sobre la malla.
- `slurms/`: versiones SLURM.
