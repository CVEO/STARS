import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50

from typing import List, Literal


class Conv3x3GNReLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, upsample: bool = False):
        super().__init__()
        self.upsample = upsample
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, (3, 3), stride=1, padding=1, bias=False
            ),
            nn.GroupNorm(32, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        if self.upsample:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=True)
        return x


class FPNBlock(nn.Module):
    def __init__(
        self,
        pyramid_channels: int,
        skip_channels: int,
        interpolation_mode: str = "nearest",
    ):
        super().__init__()
        self.skip_conv = nn.Conv2d(skip_channels, pyramid_channels, kernel_size=1)
        self.interpolation_mode = interpolation_mode

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode=self.interpolation_mode)
        skip = self.skip_conv(skip)
        x = x + skip
        return x


class SegmentationBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_upsamples: int = 0):
        super().__init__()

        blocks = [Conv3x3GNReLU(in_channels, out_channels, upsample=bool(n_upsamples))]

        if n_upsamples > 1:
            for _ in range(1, n_upsamples):
                blocks.append(Conv3x3GNReLU(out_channels, out_channels, upsample=True))

        self.block = nn.Sequential(*blocks)

    def forward(self, x):
        return self.block(x)


class MergeBlock(nn.Module):
    def __init__(self, policy: Literal["add", "cat"]):
        super().__init__()
        if policy not in ["add", "cat"]:
            raise ValueError(
                "`merge_policy` must be one of: ['add', 'cat'], got {}".format(policy)
            )
        self.policy = policy

    def forward(self, x: List[torch.Tensor]) -> torch.Tensor:
        if self.policy == "add":
            output = torch.stack(x).sum(dim=0)
        elif self.policy == "cat":
            output = torch.cat(x, dim=1)
        else:
            raise ValueError(
                "`merge_policy` must be one of: ['add', 'cat'], got {}".format(
                    self.policy
                )
            )
        return output


class FPNDecoder(nn.Module):
    def __init__(
        self,
        encoder_channels: List[int],
        encoder_depth: int = 5,
        pyramid_channels: int = 256,
        segmentation_channels: int = 128,
        num_class: int = 1,
        dropout: float = 0.2,
        merge_policy: Literal["add", "cat"] = "add",
        interpolation_mode: str = "nearest",
    ):
        super().__init__()

        self.out_channels = (
            segmentation_channels
            if merge_policy == "add"
            else segmentation_channels * 4
        )
        if encoder_depth < 3:
            raise ValueError(
                "Encoder depth for FPN decoder cannot be less than 3, got {}.".format(
                    encoder_depth
                )
            )

        encoder_channels = encoder_channels[::-1]
        encoder_channels = encoder_channels[: encoder_depth + 1]

        self.p5 = nn.Conv2d(encoder_channels[0], pyramid_channels, kernel_size=1)
        self.p4 = FPNBlock(pyramid_channels, encoder_channels[1], interpolation_mode)
        self.p3 = FPNBlock(pyramid_channels, encoder_channels[2], interpolation_mode)
        self.p2 = FPNBlock(pyramid_channels, encoder_channels[3], interpolation_mode)

        self.seg_blocks = nn.ModuleList(
            [
                SegmentationBlock(
                    pyramid_channels, segmentation_channels, n_upsamples=n_upsamples
                )
                for n_upsamples in [3, 2, 1, 0]
            ]
        )

        self.merge = MergeBlock(merge_policy)
        self.dropout = nn.Dropout2d(p=dropout, inplace=True)
        
        self.classifier = nn.Conv2d(
            self.out_channels, num_class, kernel_size=1
        )

    def forward(self, features: List[torch.Tensor], H, W) -> torch.Tensor:
        c2, c3, c4, c5 = features
        p5 = self.p5(c5)
        p4 = self.p4(p5, c4)
        p3 = self.p3(p4, c3)
        p2 = self.p2(p3, c2)

        s5 = self.seg_blocks[0](p5)
        s4 = self.seg_blocks[1](p4)
        s3 = self.seg_blocks[2](p3)
        s2 = self.seg_blocks[3](p2)

        feature_pyramid = [s5, s4, s3, s2]
        x = self.merge(feature_pyramid)
        
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        logits = self.classifier(x)

        return logits
    

class TranslationModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 1) # 最终映射
        )
    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def sample_contrastive_indices(labels, num_samples_per_class=32, ignore_index=255):
    """
    从标签图中采样用于对比学习的像素坐标索引。
    
    参数:
    - labels: [B, H, W] 的类别标签
    - num_samples_per_class: 每个类别采样的像素点数量
    - ignore_index: 忽略的类别索引（如背景或未标注区域）
    
    返回:
    - sampled_indices: 选中的像素在展平后的 [B*H*W] 中的索引
    - sampled_labels: 这些像素对应的标签
    """
    B, H, W = labels.shape
    flat_labels = labels.view(-1)
    
    # 获取当前 Batch 中存在的所有合法类别
    unique_classes = torch.unique(flat_labels)
    unique_classes = unique_classes[unique_classes != ignore_index]
    
    sampled_indices = []
    sampled_labels = []
    
    for cls in unique_classes:
        # 找到属于当前类别的所有像素位置
        cls_indices = (flat_labels == cls).nonzero(as_tuple=True)[0]
        
        # 如果该类像素太少，全部取；否则随机取 num_samples_per_class 个
        num_available = cls_indices.numel()
        num_to_sample = min(num_available, num_samples_per_class)
        
        # 随机置乱并采样
        perm = torch.randperm(num_available, device=labels.device)[:num_to_sample]
        selected_idx = cls_indices[perm]
        
        sampled_indices.append(selected_idx)
        sampled_labels.append(flat_labels[selected_idx])
    
    if len(sampled_indices) == 0:
        return None, None
        
    # 合并所有采样的点
    sampled_indices = torch.cat(sampled_indices)
    sampled_labels = torch.cat(sampled_labels)
    
    return sampled_indices, sampled_labels


class MultiModalConstraintLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward_moment_matching(self, feat_as, feat_bs):
        """匹配通道均值和标准差 (替代 MMR)"""
        total_loss = 0
        for feat_a, feat_b in zip(feat_as, feat_bs):
            mu_a = feat_a.mean(dim=[2, 3])
            mu_b = feat_b.mean(dim=[2, 3])
            std_a = feat_a.std(dim=[2, 3])
            std_b = feat_b.std(dim=[2, 3])
            total_loss = total_loss + F.mse_loss(mu_a, mu_b) + F.mse_loss(std_a, std_b)
        return total_loss / len(feat_as)

    def forward_mse(self, feat_as, feat_bs):
        """均方误差 (MSE)"""
        total_loss = 0
        for feat_a, feat_b in zip(feat_as, feat_bs):
            total_loss = total_loss + F.mse_loss(feat_a, feat_b)
        return total_loss / len(feat_as)

    def forward_orthogonality(self, shareds, specifics):
        """正交性约束 (解耦)"""
        total_loss = 0
        for shared, specific in zip(shareds, specifics):
            
            s_flat = F.normalize(shared, dim=1)
            p_flat = F.normalize(specific, dim=1)
            loss = torch.cosine_similarity(s_flat, p_flat, dim=1).mean()
            total_loss = total_loss + loss
        return total_loss /  len(shareds)

    def forward_cka(self, feat1, feat2, indices):
        """关系一致性 (CKA)"""
        C = feat1.shape[1]
        f1 = feat1.permute(0, 2, 3, 1).reshape(-1, C)[indices] # [N, C1]
        f2 = feat2.permute(0, 2, 3, 1).reshape(-1, C)[indices] # [N, C2]

        # 计算 Gram 矩阵: K = X*X^T
        K = torch.matmul(f1, f1.T)
        L = torch.matmul(f2, f2.T)

        # 中心化矩阵 H = I - 1/n
        n = K.shape[0]
        H = torch.eye(n, device=K.device) - torch.ones((n, n), device=K.device) / n

        # 中心化 Gram 矩阵: K_centered = H K H
        K_c = torch.matmul(torch.matmul(H, K), H)
        L_c = torch.matmul(torch.matmul(H, L), H)

        # 计算 CKA 分子: Tr(K_c * L_c)
        frob_norm = torch.sum(K_c * L_c) 
        
        # 计算 CKA 分母: sqrt(Tr(K_c * K_c) * Tr(L_c * L_c))
        denominator = torch.sqrt(torch.sum(K_c * K_c) * torch.sum(L_c * L_c))
        denominator = denominator.detach()
        cka_similarity = frob_norm / (denominator + 1e-6)
        
        # 目标是最大化 CKA 相似度，所以损失是 1 - cka
        return 1 - cka_similarity

    def forward_contrastive(self, feat1, feat2, labels):
        """对比学习 (InfoNCE)"""
        B, C, H, W = feat1.shape
        
        # 1. 获取采样索引
        indices, sampled_labels = sample_contrastive_indices(labels, num_samples_per_class=32, ignore_index=255)
        
        if indices is None:
            return torch.tensor(0.0, device=feat1.device)

        # 2. 提取特征并展平 [B, C, H, W] -> [B*H*W, C]
        feat1_flat = feat1.permute(0, 2, 3, 1).reshape(-1, C)
        feat2_flat = feat2.permute(0, 2, 3, 1).reshape(-1, C)
        
        # 提取被选中的像素特征
        f1 = feat1_flat[indices] # [N_sampled, C]
        f2 = feat2_flat[indices] # [N_sampled, C]
        
        # 归一化
        f1 = torch.nn.functional.normalize(f1, p=2, dim=1)
        f2 = torch.nn.functional.normalize(f2, p=2, dim=1)

        # 3. 计算相似度矩阵 (跨模态)
        # logits[i, j] 表示第一个模态的第 i 个采样点与第二个模态第 j 个采样点的相似度
        logits = torch.matmul(f1, f2.T) / self.temperature # [N, N]
        
        # 4. 定义正样本 Mask
        # 只有当 labels[i] == labels[j] 时，mask[i, j] 为 1
        # 这包含了：
        #   - i == j: 同一位置的跨模态对齐 
        #   - i != j 但类别相同: 同类跨模态对齐 
        pos_mask = (sampled_labels.unsqueeze(0) == sampled_labels.unsqueeze(1)).float().detach()
        
        # 5. 计算 InfoNCE (针对多正样本的情况)
        exp_logits = torch.exp(logits)
        # 分母：当前行所有像素的相似度总和
        denominator = exp_logits.sum(dim=1, keepdim=True)
        log_probs = logits - torch.log(denominator)
        
        # 只对正样本位置求均值
        # 这里的逻辑是：让同类像素（跨模态）的相似度在所有像素中脱颖而出
        loss = - (pos_mask * log_probs).sum(dim=1) / pos_mask.sum(dim=1)
        loss = loss.mean()
        # loss_cka = self.forward_cka(feat1, feat2, indices)
        
        return loss

    def forward_ce(self, logits, gt):
        return F.cross_entropy(logits, gt, label_smoothing=self.temperature)

import copy
class ResnetWarrpper(nn.Module):
    def __init__(self, resnet, del_first_conv=True):
        super().__init__()
        resnet = copy.deepcopy(resnet)
        if del_first_conv:
            self.conv1 = nn.Identity()
        else:
            self.conv1 = nn.Sequential(
                resnet.conv1,
                resnet.bn1,
                resnet.relu,
            )
        
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
    
    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.layer1(x1)
        x3 = self.layer2(x2)
        x4 = self.layer3(x3)
        x5 = self.layer4(x4)
        return (x2, x3, x4, x5)
        
        
        
 
class ConvBNReLU(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, *args, **kwargs):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_chan,
                              out_chan,
                              kernel_size=ks,
                              stride=stride,
                              padding=padding,
                              bias=False)
        self.bn = nn.BatchNorm2d(out_chan)
        self.relu = nn.ReLU()
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)
                
                

class SCSEModule(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.cSE = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid(),
        )
        self.sSE = nn.Sequential(nn.Conv2d(in_channels, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cSE(x) + x * self.sSE(x)

class FeatureFusionModuleSCSE(nn.Module):
    def __init__(self, in_chan, out_chan, *args, **kwargs):
        super().__init__()

        self.scse_1 = SCSEModule(in_chan)
        self.scse_2 = SCSEModule(in_chan)
        self.convblk = ConvBNReLU(in_chan * 2, out_chan, ks=1, stride=1, padding=0)
        self.scse = SCSEModule(out_chan)
        self.init_weight()

    def forward(self, fsp, fcp):
        fsp = self.scse_1(fsp)
        fcp = self.scse_2(fcp)
        fcat = torch.cat([fsp, fcp], dim=1)
        feat = self.convblk(fcat)
        feat_out = self.scse(feat)
        return feat_out

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)


class FeatureFusionModuleSCSE_res(nn.Module):
    def __init__(self, in_chan, out_chan, *args, **kwargs):
        super().__init__()

        self.scse_1 = SCSEModule(in_chan)
        self.scse_2 = SCSEModule(in_chan)
        self.convblk = ConvBNReLU(in_chan * 2, out_chan, ks=1, stride=1, padding=0)
        self.scse = SCSEModule(out_chan)
        self.init_weight()

    def forward(self, fsp, fcp):
        fsp = self.scse_1(fsp)
        fcp = self.scse_2(fcp)
        fcat = torch.cat([fsp, fcp], dim=1)
        feat = self.convblk(fcat)
        feat_out = self.scse(feat)
        feat_out =  feat_out + fsp
        feat_out = torch.cat([feat_out, fcp], dim=1)
        return feat_out

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

class STARS(nn.Module):
    '''
    Shared-specific Translation and Alignment for multi-modal Remote Sensing Semantic Segmentation
    '''
    
    def __init__(self, num_classes=8, sar_inc=1, rgb_inc = 3):
        super().__init__()
        res = resnet50(pretrained=True)
        self.loss = MultiModalConstraintLoss()
        # 1. 编码器
        self.shared_encoder = ResnetWarrpper(res, del_first_conv=True)
        self.spec_sar = ResnetWarrpper(res, del_first_conv=True)
        self.spec_rgb = ResnetWarrpper(res, del_first_conv=True)
        
        self.sar_stem = nn.Sequential(nn.Conv2d(sar_inc, 64, 7, stride=2, padding=3, bias=False),
                                    nn.BatchNorm2d(64),
                                    nn.ReLU(inplace=True))
        
        self.rgb_stem = nn.Sequential(nn.Conv2d(rgb_inc, 64, 7, stride=2, padding=3, bias=False),
                                    nn.BatchNorm2d(64),
                                    nn.ReLU(inplace=True))


        channels = (128, 256, 512, 1024)
        
        trans_idxs = [1, 2, 3, 4]
        
        self.trans_idxs = trans_idxs

        # 2. 翻译模块 (跨模态风格转换)
        self.A2B = nn.ModuleList(
            [TranslationModule(channels[i]) for i in trans_idxs]
        )
        self.B2A = nn.ModuleList(
            [TranslationModule(channels[i]) for i in trans_idxs]
        )

        # 3. 融合与解码
        self.fuse_sar = nn.ModuleList(
            [
                FeatureFusionModuleSCSE_res(
                    channels[i], channels[i]
                )
                for i in trans_idxs
            ]
        )
        self.fuse_rgb = nn.ModuleList(
            [
                FeatureFusionModuleSCSE_res(
                    channels[i], channels[i]
                )
                for i in trans_idxs
            ]
        )
        channels_double = [2 * channels[i] for i in trans_idxs]
        self.decoder_sar = self._make_decoder(channels_double, num_classes)
        self.decoder_rgb = self._make_decoder(channels_double, num_classes)
        self.decoder_joint = self._make_decoder(channels_double, num_classes)

    def _make_decoder(self, in_ch, out_ch):
        return FPNDecoder(
            in_ch,
            4,
            segmentation_channels=128,
            num_class=out_ch
        )

    def random_replace(self, sar_trans, rgb_trans, sar_shares, rgb_shares):
        pass
        return sar_trans, sar_shares

    def forward(self, x_sar=None, x_rgb=None, gt=None):
        res = {}
        # 处理 SAR
        if self.training:
            H, W = x_sar.shape[2:]
            x1_sar = self.sar_stem(x_sar)
            sar_shares = self.shared_encoder(x1_sar)
            sar_specs = self.spec_sar(x1_sar)
            sar_trans = []
            for i, m in enumerate(self.A2B):
                sar_trans.append(m(sar_shares[i]))

            x1_rgb = self.rgb_stem(x_rgb)
            rgb_shares = self.shared_encoder(x1_rgb)
            rgb_specs = self.spec_rgb(x1_rgb)
            rgb_trans = []
            for i, m in enumerate(self.B2A):
                rgb_trans.append(m(rgb_shares[i]))

            sar2rgb_mse = self.loss.forward_mse(sar_trans, [ t.detach() for t in rgb_shares])
            rgb2sar_mse = self.loss.forward_mse(rgb_trans, [ t.detach() for t in sar_shares])
            
            infceloss_1 = self.loss.forward_contrastive(sar_shares[-1], rgb_shares[-1], gt)
            infceloss_2 = self.loss.forward_contrastive(sar_shares[-2], rgb_shares[-2], gt)
            
            # sar2rgb_mloss = self.loss.forward_moment_matching(sar_shares[-2:], [ t.detach() for t in rgb_shares[-2:]])
            # rgb2sar_mloss = self.loss.forward_moment_matching(rgb_shares[-2:], [ t.detach() for t in sar_shares[-2:]])
                        
            yizhixing_loss = sar2rgb_mse + rgb2sar_mse + infceloss_1 + infceloss_2

            fuse_rgb = []
            for i, m in enumerate(self.fuse_rgb):
                fuse_rgb.append(m(rgb_specs[i], rgb_shares[i]))
            rgb_loigts = self.decoder_rgb(fuse_rgb, H, W)

            rgb_ce = self.loss.forward_ce(rgb_loigts, gt)
        
            fuse_sar = []
            for i, m in enumerate(self.fuse_sar):
                fuse_sar.append(m(sar_specs[i], sar_shares[i]))
                
            sar_loigts = self.decoder_sar(fuse_sar, H, W)
            
            sar_ce = self.loss.forward_ce(sar_loigts, gt)
            
            joints = [
                torch.cat([sar_shares[i-1], rgb_shares[i-1]], dim=1)  for i in self.trans_idxs
            ]
            joint_loigts = self.decoder_joint(joints, H, W)
            
            joint_ce = self.loss.forward_ce(joint_loigts, gt)
            
            total_loss = rgb_ce + sar_ce + joint_ce + 0.1 * yizhixing_loss
            
            res['loss'] = total_loss
            res['rgb_loigts'] = rgb_loigts
            res['sar_loigts'] = sar_loigts
            res['joint_loigts'] = joint_loigts
        
        else:
            
            if x_sar is not None:
                x1_sar = self.sar_stem(x_sar)
                sar_shares = self.shared_encoder(x1_sar)
                sar_specs = self.spec_sar(x1_sar)
                fuse_sar = []
                for i, m in enumerate(self.fuse_sar):
                    fuse_sar.append(m(sar_specs[i], sar_shares[i]))
                sar_loigts = self.decoder_sar(fuse_sar, x_sar.shape[2], x_sar.shape[3])
                sar2rgb_feats = []
                for i, m in enumerate(self.A2B):
                    sar2rgb_feats.append(m(sar_shares[i]))
                res['sar2rgb_feats'] = sar2rgb_feats
                res['sar_loigts'] = sar_loigts

            if x_rgb is not None:
                x1_rgb = self.rgb_stem(x_rgb)
                rgb_shares = self.shared_encoder(x1_rgb)
                rgb_specs = self.spec_rgb(x1_rgb)
                fuse_rgb = []
                for i, m in zip(self.trans_idxs, self.fuse_rgb):
                    fuse_rgb.append(m(rgb_specs[i-1], rgb_shares[i-1]))
                rgb_loigts = self.decoder_rgb(fuse_rgb, x_rgb.shape[2], x_rgb.shape[3])
                res['rgb_loigts'] = rgb_loigts
                rgb2sar_feats = []
                for i, m in enumerate(self.B2A):
                    rgb2sar_feats.append(m(rgb_shares[i-1]))
                res['rgb2sar_feats'] = rgb2sar_feats
                
                

        return res

            