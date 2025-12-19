import torch

ckpt = torch.load('/home/ivlab3/GaussianFormer/out/prob/state_dict.pth', map_location='cpu')
state_dict = ckpt.get('state_dict', ckpt)

print('lateral 0:', state_dict['img_neck.lateral_convs.0.conv.weight'].shape)
print('fpn 0:', state_dict['img_neck.fpn_convs.0.conv.weight'].shape)

