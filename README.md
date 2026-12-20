# Visión por computadora con aprendizaje profundo

Un curso práctico sobre **Computer Vision con PyTorch y torchvision**. Recorre paso a paso desde cómo se representa una imagen digital hasta entrenar redes convolucionales, aplicar *transfer learning* con Grad-CAM, hacer *fine-tuning* de un detector de objetos (Faster R-CNN) y construir una U-Net desde cero para segmentación semántica.

**Requisitos recomendados:** nociones básicas de Python y fundamentos de aprendizaje automático (como los cubiertos en [shallow-learning-course](https://github.com/Nicaragua-AI/shallow-learning-course)). No necesitas una computadora con GPU propia: puedes ejecutar todos los laboratorios gratis en **Google Colab con GPU T4**.

---

## Ruta de aprendizaje

Sigue el orden de los 5 capítulos (10 laboratorios). Los laboratorios `1a` y `1b` corren rápido en CPU; a partir de `2a`, y especialmente en `3a`, `3b`, `4b` y `5b`, te recomendamos activar una GPU (como la T4 gratuita de Google Colab).

| Cap. | Laboratorio | Tema central | GPU | Colab |
|---|---|---|---|---|
| 1 | [lab1a · Representación de imágenes](lab1a_image_representations.ipynb) | Tensores `(C, H, W)`, RGB/HSV, histogramas, normalización y aumentos | Opcional | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicaragua-AI/computer-vision-course/blob/main/lab1a_image_representations.ipynb) |
| 1 | [lab1b · Mapa de tareas de CV](lab1b_cv_tasks_overview.ipynb) | Clasificación, detección, segmentación de instancias y semántica | Opcional | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicaragua-AI/computer-vision-course/blob/main/lab1b_cv_tasks_overview.ipynb) |
| 2 | [lab2a · Redes neuronales en PyTorch](lab2a_neural_networks.ipynb) | `nn.Module`, activaciones, entropía cruzada y bucle de entrenamiento en MNIST | Opcional | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicaragua-AI/computer-vision-course/blob/main/lab2a_neural_networks.ipynb) |
| 2 | [lab2b · Sobreajuste y regularización](lab2b_overfitting_regularization.ipynb) | Weight decay, Dropout, BatchNorm, optimizadores y aumentos en FashionMNIST | Recomendada | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicaragua-AI/computer-vision-course/blob/main/lab2b_overfitting_regularization.ipynb) |
| 3 | [lab3a · Arquitectura CNN y mapas](lab3a_cnn_architecture.ipynb) | Convoluciones, pooling, filtros aprendidos y feature maps en SVHN | Recomendada | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicaragua-AI/computer-vision-course/blob/main/lab3a_cnn_architecture.ipynb) |
| 3 | [lab3b · Transfer Learning y Grad-CAM](lab3b_transfer_learning.ipynb) | ResNet-18 preentrenada en EuroSAT: extracción, fine-tuning y explicabilidad | Recomendada | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicaragua-AI/computer-vision-course/blob/main/lab3b_transfer_learning.ipynb) |
| 4 | [lab4a · Fundamentos de detección](lab4a_detection_basics.ipynb) | Bounding boxes, IoU, NMS, Faster R-CNN y curva Precision-Recall / mAP | Opcional | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicaragua-AI/computer-vision-course/blob/main/lab4a_detection_basics.ipynb) |
| 4 | [lab4b · Fine-tuning de Faster R-CNN](lab4b_detection_finetuning.ipynb) | Dataset personalizado, entrenamiento de detector y mAP en Penn-Fudan | Recomendada | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicaragua-AI/computer-vision-course/blob/main/lab4b_detection_finetuning.ipynb) |
| 5 | [lab5a · Segmentación semántica](lab5a_semantic_segmentation.ipynb) | FCN, convoluciones dilatadas, DeepLabV3 y métrica mIoU | Opcional | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicaragua-AI/computer-vision-course/blob/main/lab5a_semantic_segmentation.ipynb) |
| 5 | [lab5b · U-Net desde cero](lab5b_unet.ipynb) | Encoder-decoder, skip connections, Dice y ablación en Oxford-IIIT Pet | Recomendada | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicaragua-AI/computer-vision-course/blob/main/lab5b_unet.ipynb) |

Cada laboratorio incluye explicación teórica, videos recomendados, código guiado, guías para interpretar los resultados, un **reto práctico** con pistas y una **solución de referencia** etiquetada como `solution` al final del cuaderno.

<details>
<summary><strong>Calendario sugerido para club de estudio (10 sesiones de 90 min)</strong></summary>

| Sesión | Laboratorio | Enfoque sugerido |
|---|---|---|
| 1 | `lab1a` | Tensores de imágenes, canales, normalización y aumentos |
| 2 | `lab1b` | Mapa completo de tareas de visión con modelos preentrenados |
| 3 | `lab2a` | Primer bucle de entrenamiento en PyTorch (`train` / `val` / `test`) |
| 4 | `lab2b` | Diagnóstico de sobreajuste, regularización y optimizadores |
| 5 | `lab3a` | Convoluciones, pooling y visualización de filtros / mapas de activación |
| 6 | `lab3b` | Transfer learning (extracción vs. fine-tuning) e interpretación con Grad-CAM |
| 7 | `lab4a` | Cajas, IoU, NMS y evaluación con Precision-Recall / mAP |
| 8 | `lab4b` | Fine-tuning de Faster R-CNN sobre un conjunto propio |
| 9 | `lab5a` | Predicción densa por píxel con FCN, DeepLabV3 y mIoU |
| 10 | `lab5b` | Construcción de U-Net desde cero y ablación de *skip connections* |

</details>

---

## Cómo empezar

### Opción A · Google Colab con GPU gratuita (recomendada)

1. Haz clic en el botón **Open in Colab** del laboratorio que quieras abrir.
2. En el menú superior, elige **Archivo → Guardar una copia en Drive** (*File → Save a copy in Drive*) para conservar tus cambios y respuestas.
3. **Activa la GPU** en los laboratorios con entrenamiento (`2b`, `3a`, `3b`, `4b`, `5b`): ve a **Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU** (*Runtime → Change runtime type → T4 GPU*).
4. Ejecuta las celdas en orden con **`Shift + Enter`**.

- **PyTorch y torchvision ya vienen preinstalados en Colab.**
- En **`lab4b`**, si quieres calcular mAP estándar con `torchmetrics`, puedes ejecutar `!pip install -q torchmetrics` (si no se instala, el cuaderno igualmente ejecuta un evaluador manual incluido).
- Los datasets educativos (MNIST, FashionMNIST, SVHN, EuroSAT, Penn-Fudan y Oxford-IIIT Pet) se descargan automáticamente en una carpeta temporal `data/`.

### Opción B · Instalación local

<details>
<summary><strong>Pasos para macOS, Linux y Windows</strong></summary>

Te recomendamos usar **Python 3.11 o 3.12**. Clona el repositorio y crea un entorno virtual:

```bash
git clone https://github.com/Nicaragua-AI/computer-vision-course.git
cd computer-vision-course
python3 -m venv .venv
source .venv/bin/activate  # En Windows PowerShell: .venv\Scripts\Activate.ps1
```

1. Instala **PyTorch y torchvision** adecuados a tu hardware (CUDA si tienes GPU NVIDIA, o versión estándar en macOS/CPU) siguiendo el selector oficial de [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).
2. Instala el resto de dependencias del curso:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name curso-cv --display-name "Python (curso CV)"
python -m jupyterlab
```

En Windows PowerShell, si se bloquea `Activate.ps1`, puedes ejecutar `.venv\Scripts\python.exe -m pip ...` y `.venv\Scripts\python.exe -m jupyterlab` sin activar scripts.

</details>

---

## Mini glosario inglés → español

| Inglés en el código | Significado en el curso | Inglés en el código | Significado en el curso |
|---|---|---|---|
| `tensor` / `(C, H, W)` | Arreglo multidimensional / canales, alto, ancho | `backbone` / `head` | Extractor de características / capa clasificadora final (`head`) |
| `stride` / `padding` | Paso del filtro / relleno de bordes | `feature map` | Mapa de activaciones de una capa convolucional |
| `weight decay` / `dropout` | Regularización L2 / apagado aleatorio de neuronas | `fine-tuning` | Reentrenar pesos preentrenados en una nueva tarea |
| `bounding box` / `IoU` | Caja delimitadora / Intersección sobre Unión | `NMS` / `mAP` | Supresión de no-máximos / Precisión media promedio |
| `mask` / `mIoU` | Máscara por píxel / IoU medio entre clases | `skip connection` | Conexión directa entre encoder y decoder (U-Net) |

---

## Resolver problemas frecuentes

| Síntoma | Qué revisar |
|---|---|
| El entrenamiento es muy lento (`Using device: cpu`) | En Google Colab activa **Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU**. |
| `CUDA out of memory` | Reduce `BATCH_SIZE` a la mitad (por ejemplo de `32` a `16`, o de `4` a `2` en `lab4b`) y reinicia el entorno. |
| Error al descargar una imagen de COCO o un dataset | Comprueba tu conexión a internet y vuelve a ejecutar la celda; algunos servidores públicos tienen pausas momentáneas. |
| `torchmetrics not installed` en `lab4b` | Es opcional: el notebook usa automáticamente un evaluador manual, o puedes instalarlo con `pip install torchmetrics`. |
| `NameError` después de editar | Reinicia el kernel y ejecuta las celdas desde la primera en orden. |
