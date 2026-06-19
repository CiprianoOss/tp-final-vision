# Clasificacion de tumores cerebrales en MRI

Trabajo final de Vision Artificial. El objetivo es clasificar resonancias
magneticas cerebrales en cuatro clases mutuamente excluyentes:

- `glioma`
- `meningioma`
- `pituitary`
- `no_tumor`

El proyecto usa el dataset publico
[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
de Kaggle, publicado con licencia CC BY 4.0.

## Metodologia

1. Auditar el dataset, remover duplicados exactos y preparar splits sin fuga.
2. Entrenar una ResNet18 preentrenada en ImageNet.
3. Entrenar primero el clasificador y luego hacer fine-tuning de `layer4`.
4. Evaluar accuracy, precision, recall, F1, matriz de confusion y latencia.
5. Aplicar Grad-CAM a predicciones correctas e incorrectas.
6. Comparar este baseline con una CNN propia y otras configuraciones.

El conjunto `Testing` provisto por Kaggle queda reservado para la evaluacion
final. La auditoria encontro 187 copias redundantes dentro de las particiones
originales. Se conserva una sola imagen por hash y se separan 200 imagenes
unicas por clase para validacion.

| Split | Glioma | Meningioma | No tumor | Pituitary | Total |
|---|---:|---:|---:|---:|---:|
| Train | 1.200 | 1.186 | 1.081 | 1.162 | 4.629 |
| Validation | 200 | 200 | 200 | 200 | 800 |
| Test | 386 | 398 | 400 | 400 | 1.584 |

La loss usa pesos de clase calculados sobre `train` para compensar el pequeno
desbalance que queda despues de deduplicar.

## Resultados

Las variantes se compararon exclusivamente sobre validation para evitar usar
test durante la seleccion del modelo.

| Variante | Accuracy validation | Macro-F1 | Latencia CPU media |
|---|---:|---:|---:|
| ResNet18, fine-tuning completo | **98,25%** | **98,25%** | 29,87 ms |
| ResNet18, sin augmentation | 97,63% | 97,63% | 27,17 ms |
| ResNet18, augmentation fuerte | 97,63% | 97,62% | 23,65 ms |
| ResNet18, fine-tuning de `layer4` | 97,13% | 97,14% | 43,00 ms |
| CNN propia desde cero | 93,13% | 93,14% | **10,28 ms** |
| ResNet18 congelada | 87,75% | 87,76% | 30,18 ms |

El modelo seleccionado fue ResNet18 con fine-tuning completo. En el conjunto
final de test obtuvo:

- Accuracy: **94,38%** (1.495 de 1.584 imagenes).
- Macro-F1: **94,23%**.
- Principal error: gliomas predichos como meningiomas (44 casos).

Los resultados detallados, matrices de confusion, curvas, Grad-CAM y
visualizaciones PCA/t-SNE se encuentran en `artifacts/metrics/` y `reports/`.

## Instalacion

El entorno fue verificado con Python 3.14. En Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

La computadora actual no tiene una GPU NVIDIA, por lo que el pipeline funciona
localmente con CPU, pero el entrenamiento completo sera mucho mas rapido en
Google Colab o en otra maquina con GPU.

## Flujo de trabajo

Descargar y extraer el dataset:

```powershell
.\scripts\download_dataset.ps1
```

Auditar archivos, dimensiones y duplicados:

```powershell
python -m src.data.audit_dataset
```

Preparar los splits:

```powershell
python -m src.data.prepare_dataset
```

Entrenar el baseline:

```powershell
python -m src.training.train --config configs/resnet18_finetune.yaml
```

Antes del entrenamiento completo se puede comprobar todo el flujo con:

```powershell
python -u -m src.training.train `
  --config configs/resnet18_finetune.yaml `
  --quick-test
```

El modo rapido usa un subconjunto pequeno, una epoca por etapa y guarda
resultados con el sufijo `_quick_test`, por lo que no reemplaza el modelo final.

Evaluar el modelo seleccionado sobre test:

```powershell
python -m src.evaluation.evaluate `
  --config configs/resnet18_full_finetune.yaml `
  --checkpoint artifacts/checkpoints/resnet18_full_finetune_best.pt
```

Generar Grad-CAM para aciertos y errores:

```powershell
python -m src.explainability.gradcam `
  --config configs/resnet18_full_finetune.yaml `
  --checkpoint artifacts/checkpoints/resnet18_full_finetune_best.pt
```

Visualizar las features del mejor modelo con PCA y t-SNE:

```powershell
python -m src.visualization.embeddings `
  --config configs/resnet18_full_finetune.yaml `
  --checkpoint artifacts/checkpoints/resnet18_full_finetune_best.pt `
  --split validation
```

## Variantes experimentales

Las seis variantes evaluadas son:

1. CNN propia entrenada desde cero.
2. ResNet18 como extractor congelado.
3. ResNet18 con fine-tuning de `layer4`.
4. ResNet18 con fine-tuning completo.
5. ResNet18 sin data augmentation.
6. ResNet18 con augmentation mas fuerte.

Cada variante se entrena con su archivo dentro de `configs/`. Para compararlas,
primero se evalua cada checkpoint sobre `validation`, por ejemplo:

```powershell
python -m src.evaluation.evaluate `
  --config configs/custom_cnn.yaml `
  --checkpoint artifacts/checkpoints/custom_cnn_best.pt `
  --split validation
```

Cuando existan las metricas de validation, la tabla comparativa se genera con:

```powershell
python -m src.evaluation.compare_experiments
```

Las cinco variantes adicionales pueden reproducirse de manera secuencial con:

```powershell
.\scripts\run_remaining_experiments.ps1
```

El script entrena cada variante, la evalua solamente sobre validation y
actualiza la tabla comparativa. Puede dejarse ejecutando varias horas en CPU.

El conjunto de test no debe usarse para elegir entre variantes. Se evalua sobre
test solamente el modelo seleccionado mediante validation.

Los datos y checkpoints estan excluidos de Git. Las metricas, tablas y figuras
si se versionan porque forman parte de los resultados del trabajo.
