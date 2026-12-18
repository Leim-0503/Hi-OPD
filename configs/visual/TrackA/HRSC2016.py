# Hi-OPD | visual/TrackA/HRSC2016
model = {'backbone': {'image_model': {'frozen_modules': [],
                              'model_name': 'tiny',
                              'type': 'ConvNextVisionBackbone'},
              'text_model': {'eval_num_prompts': 5,
                             'eval_sampling': 'linspace',
                             'expected_num_classes': 153,
                             'missing_policy': 'error',
                             'normalize': True,
                             'support_bank_path': 'checkpoints/support_feats_selected.pth',
                             'train_num_prompts': (1, 2, 3, 5),
                             'type': 'MultiSupportPromptBackbone',
                             'verbose': True},
              'type': 'MultiModalYOLOBackbone'},
 'bbox_head': {'bbox_coder': {'type': 'WeDetectDistancePointBBoxCoder'},
               'head_module': {'embed_dims': 768,
                               'in_channels': [256, 512, 1024],
                               'model_size': 'tiny',
                               'num_classes': 23,
                               'type': 'YOLOWorldHeadModule',
                               'use_bn_head': True},
               'loss_bbox': {'bbox_format': 'xyxy',
                             'iou_mode': 'ciou',
                             'loss_weight': 7.5,
                             'reduction': 'sum',
                             'return_iou': False,
                             'type': 'mmyoloIoULoss'},
               'loss_cls': {'loss_weight': 0.5,
                            'reduction': 'none',
                            'type': 'CrossEntropyLoss',
                            'use_sigmoid': True},
               'loss_dfl': {'loss_weight': 0.375,
                            'reduction': 'mean',
                            'type': 'DistributionFocalLoss'},
               'prior_generator': {'offset': 0.5,
                                   'strides': [8, 16, 32],
                                   'type': 'MlvlPointGenerator'},
               'type': 'YOLOWorldHead'},
 'data_preprocessor': {'bgr_to_rgb': True,
                       'mean': [0.0, 0.0, 0.0],
                       'std': [255.0, 255.0, 255.0],
                       'type': 'YOLOWDetDataPreprocessor'},
 'mm_neck': False,
 'neck': {'model_size': 'tiny', 'type': 'CSPRepBiFPANNeck'},
 'num_test_classes': 23,
 'num_train_classes': 23,
 'test_cfg': {'max_per_img': 600,
              'multi_label': True,
              'nms': {'iou_threshold': 0.7, 'type': 'nms'},
              'nms_pre': 30000,
              'score_thr': 0.001},
 'train_cfg': {'assigner': {'alpha': 0.5,
                            'beta': 6.0,
                            'eps': 1e-09,
                            'num_classes': 23,
                            'topk': 10,
                            'type': 'BatchTaskAlignedAssigner',
                            'use_ciou': True}},
 'type': 'YOLOWorldDetector'}

default_scope = 'mmdet'

default_hooks = {'checkpoint': {'interval': 1, 'type': 'CheckpointHook'},
 'logger': {'interval': 50, 'type': 'LoggerHook'},
 'param_scheduler': {'type': 'ParamSchedulerHook'},
 'sampler_seed': {'type': 'DistSamplerSeedHook'},
 'timer': {'type': 'IterTimerHook'},
 'visualization': {'type': 'mmdet.DetVisualizationHook'}}

env_cfg = {'cudnn_benchmark': False,
 'dist_cfg': {'backend': 'nccl'},
 'mp_cfg': {'mp_start_method': 'fork', 'opencv_num_threads': 0}}

log_processor = {'by_epoch': True, 'type': 'LogProcessor', 'window_size': 50}

log_level = 'INFO'

load_from = 'checkpoints/epoch_8.pth'

resume = False

custom_imports = {'allow_failed_imports': False, 'imports': ['wedetect']}

launcher = 'none'

test_cfg = {'type': 'TestLoop'}

test_dataloader = {'batch_size': 1,
 'dataset': {'class_text_path': 'data/rs153/texts/class_texts_HRSC2016_rs153_global.json',
             'dataset': {'ann_file': 'annotations/instances_val_HRSC2016_filtered.json',
                         'batch_shapes_cfg': None,
                         'data_prefix': {'img': 'images/val/'},
                         'data_root': 'data/rs153',
                         'debug_mode': False,
                         'metainfo': {'classes': ('ship',
                                                  'warship',
                                                  'submarine',
                                                  'hovercraft',
                                                  'oil_tanker',
                                                  'medical_ship',
                                                  'container_ship',
                                                  'yacht',
                                                  'aircraft_carrier',
                                                  'Arleigh Burke DD',
                                                  'Austin LL',
                                                  'Commander',
                                                  'Enterprise',
                                                  'LHA LL',
                                                  'LSD_41 LL',
                                                  'Merchant',
                                                  'Midway',
                                                  'Nimitz',
                                                  'Perry FF',
                                                  'Sanantonio AS',
                                                  'Ticonderoga',
                                                  'Car carrier',
                                                  'Cruise ship')},
                         'test_mode': True,
                         'type': 'WeCocoDataset'},
             'pipeline': [{'backend_args': None, 'type': 'LoadImageFromFile'},
                          {'scale': (896, 896), 'type': 'WeDetectKeepRatioResize'},
                          {'allow_scale_up': False,
                           'pad_val': {'img': 114},
                           'scale': (896, 896),
                           'type': 'WeDetectLetterResize'},
                          {'_scope_': 'mmdet', 'type': 'LoadAnnotations', 'with_bbox': True},
                          {'type': 'LoadText'},
                          {'meta_keys': ('img_id',
                                         'img_path',
                                         'ori_shape',
                                         'img_shape',
                                         'scale_factor',
                                         'pad_param',
                                         'texts'),
                           'type': 'PackDetInputs'}],
             'type': 'MultiModalDataset'},
 'drop_last': False,
 'num_workers': 2,
 'persistent_workers': True,
 'pin_memory': True,
 'sampler': {'shuffle': False, 'type': 'DefaultSampler'}}

test_evaluator = {'ann_file': 'data/rs153/annotations/instances_val_HRSC2016_filtered.json',
 'classwise': True,
 'metric': 'bbox',
 'prefix': 'HRSC2016',
 'type': 'CocoMetric'}

visualizer = {'name': 'visualizer',
 'type': 'mmdet.DetLocalVisualizer',
 'vis_backends': [{'type': 'LocalVisBackend'}]}

find_unused_parameters = True

work_dir = 'work_dirs/visual/TrackA/HRSC2016'
