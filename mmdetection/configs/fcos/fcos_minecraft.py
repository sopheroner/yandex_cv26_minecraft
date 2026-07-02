# Указываю базовую модель
_base_ = "fcos_r50-caffe_fpn_gn-head_1x_coco.py"

# Определяю количество классов у новой модели
model = dict(
    bbox_head=dict(num_classes=17)
)

# Настройки оптимизатора
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(_delete_=True, type='Adam', lr=0.0001, weight_decay=0.0001))
# # Настройки скорости обучения
# lr_config = dict(
#     policy='step',
#     step=[8, 11]  # Уменьшить LR на 8 и 11 эпохах
# )

# Общая продолжительность обучения


# Указываю датасет для обучения
dataset_type = 'CocoMinecraftDataset'
data_root = 'datasets/minecraft/'

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(512, 512), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]


# Описываю train_dataloader
train_dataloader = dict(
    batch_size=16,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="train/annotations.json",
        data_prefix=dict(img='train'),
        pipeline=train_pipeline
    )
)

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=10),
)
runner = dict(type='EpochBasedRunner', default_hooks=default_hooks)

train_cfg = dict(
    type='EpochBasedTrainLoop',  # The training loop type. Refer to https://github.com/open-mmlab/mmengine/blob/main/mmengine/runner/loops.py
    max_epochs=50,  # Maximum training epochs
    val_interval=1)  # Validation intervals. Run validation every epoch.

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(512, 512), keep_ratio=True),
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

test_dataloader = dict(
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="test/annotations.json",
        data_prefix=dict(img='test'),
        pipeline=test_pipeline
    )
)

val_evaluator = dict(
    ann_file=data_root + 'valid/annotations.json',
)
