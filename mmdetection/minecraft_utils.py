import cv2
from mmengine.registry import init_default_scope
from mmdet.datasets.coco_minecraft import CocoMinecraftDataset
from mmdet.visualization import DetLocalVisualizer
import random
import os

# Эта строчка необходима для корректной работы с регистрами mmdetection
# Благодаря регистру mmdetection объекты (модели, backbone, датасеты и т.д.)
# создаются автоматически на основе словарей конфигурации.
init_default_scope('mmdet')


def load_dataset(mode) -> CocoMinecraftDataset:
    # Относительный путь до корневой папки с данными
    data_root = './datasets/minecraft/'

    reading_labels_pipeline = [
        dict(type='LoadImageFromFile'),
        dict(type='LoadAnnotations', with_bbox=True),
        dict(type='PackDetInputs')
    ]
    dataset = CocoMinecraftDataset(
        data_root=data_root,
        ann_file=f"{mode}/annotations.json",
        data_prefix=dict(img=mode),
        pipeline=reading_labels_pipeline,
    )
    return dataset


def visialize_sample(mode: str, sample_number=None, jupyter_mode=True) -> None:
    # Считаем датасет
    dataset: CocoMinecraftDataset = load_dataset(mode)
    if sample_number is None:
        sample_number = random.randint(0, len(dataset) - 1)

    # Подготовим данные для отрисовки
    sample = dataset[sample_number]

    # Переведем картинку из тензора (CxHxW) к numpy-массиву (HxWxC)
    img = sample['inputs']
    img = img.permute(1, 2, 0).cpu().numpy()
    # Переведем боксы в формат numpy массивов

    data_sample = sample['data_samples']
    gt_instances = data_sample.gt_instances
    gt_instances.bboxes = gt_instances.bboxes.tensor.numpy()

    # Для отрисовки воспользуемся классом DetLocalVisualizer из mmdetection
    visualizer = DetLocalVisualizer()
    visualizer.dataset_meta = dataset.metainfo
    visualizer.add_datasample(
        name='result',
        image=img,
        data_sample=data_sample,
        draw_gt=True,
        draw_pred=False,
        show=False
    )
    viz = visualizer.get_image()
    viz = cv2.cvtColor(viz, cv2.COLOR_BGR2RGB)

    # Добавил разные варианты визуализации для юпитера и для обычного py файла. Суть в том, чтобы в юпитере картинка рисовалась
    # прямо в ноутбук, а не отдельным окном
    if jupyter_mode:
        import matplotlib.pyplot as plt
        plt.title(os.path.basename(sample['data_samples'].get('img_path')))
        plt.imshow(viz)
    else:
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        plt.title(os.path.basename(sample['data_samples'].get('img_path')))
        plt.imshow(viz)
        plt.show()


# visialize_sample('train', sample_number=0, jupyter_mode=False)
