# Указываю базовую модель
_base_ = "fcos_r50-caffe_fpn_gn-head_1x_coco.py"

# Определяю количество классов у новой модели
model = dict(
    bbox_head=dict(num_classes=18)
)

# Настройки оптимизатора
optimizer = dict(type='AdamW', lr=0.0001)

# Настройки скорости обучения
lr_config = dict(
    policy='step',
    step=[8, 11]  # Уменьшить LR на 8 и 11 эпохах
)

# Общая продолжительность обучения
runner = dict(type='EpochBasedRunner', max_epochs=12)


# Указываю датасет для обучения
dataset_type = 'CocoMinecraftDataset'
data_root = 'datasets/minecraft/'

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', img_scale=(512, 512), keep_ratio=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='Pad', size_divisor=32),
    dict(type='PackDetInputs'),
]


# Описываю train_dataloader
train_dataloader = dict(
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="train/annotations.json",
        data_prefix=dict(img='train'),
        pipeline=train_pipeline
    )
)

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs')
]

# Описываю val_dataloader
val_dataloader = dict(
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="valid/annotations.json",
        data_prefix=dict(img='valid'),
        pipeline=test_pipeline
    )
)

val_evaluator = dict(
    ann_file=data_root + 'valid/annotations.json',
)
