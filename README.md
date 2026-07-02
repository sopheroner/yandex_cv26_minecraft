# Minecraft Mob Detection

Проект по детекции мобов Minecraft на изображениях и видео.

## Описание проекта

В этом проекте решается задача компьютерного зрения: необходимо находить мобов Minecraft на изображениях и определять их положение с помощью bounding boxes.

Проект включает подготовку датасета, обучение моделей детекции объектов, запуск инференса и визуализацию результатов.

## Классы объектов

В датасете используются следующие классы мобов:

```'bee', 'chicken', 'cow', 'creeper', 'enderman', 'fox', 'frog', 'ghast', 'goat', 'llama', 'pig', 'sheep', 'skeleton', 'spider', 'turtle', 'wolf', 'zombie'```

## Используемые технологии

* Python
* Jupyter Notebook
* PyTorch
* MMDetection
* Ultralytics YOLO
* OpenCV
* Pandas
* Matplotlib
* Seaborn
* COCO Dataset Format
* YOLO Dataset Format

## Структура проекта

```text
.
├── datasets/              # Датасет с изображениями и разметкой
├── artifacts/             # Результаты работы моделей
├── configs/               # Конфигурации моделей
├── work_dirs/             # Результаты обучения FCOS
├── runs/                  # Результаты обучения YOLO
├── notebook_EDA.ipynb     # Основной ноутбук с анализом и экспериментами
└── README.md
```

## Что реализовано

* загрузка и анализ датасета;
* визуализация распределения классов;
* конвертация разметки из COCO-формата в YOLO-формат;
* обучение модели FCOS;
* обучение модели YOLO;
* запуск инференса на изображениях;
* запуск инференса на видео;
* визуальное сравнение результатов детекции.

## Примеры результатов

### FCOS model
![FCOS inference](./mmdetection/artifacts/inference/vis/fcos_result.jpg)

### YOLO model
![YOLO inference](mmdetection/artifacts/inference/vis/yolo_result.jpg)


## Итог

Проект демонстрирует полный пайплайн решения задачи object detection: от подготовки данных и обучения моделей до запуска инференса и визуализации предсказаний.
