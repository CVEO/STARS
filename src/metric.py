import torch
import torch.nn as nn
import torch.distributed as dist
class SegmentationMetric(nn.Module):
    def __init__(self, nclass, ignore_index=255, id2label=None, label2id=None):
        
        super(SegmentationMetric, self).__init__()
        
        self.nclass = nclass
        
        self.id2label = id2label
        self.label2id = label2id
        if id2label is None:
            self.id2label = {i: f"class_{i}" for i in range(nclass)}
        if label2id is None:
            self.label2id = {f"class_{i}": i for i in range(nclass)}
        self.confusion_matrix = torch.zeros((nclass, nclass))
        self.ignore_index = ignore_index

    def to(self, device):
        self.confusion_matrix = self.confusion_matrix.to(device)


    def update_cfm(self, cfm):
        if cfm.shape[0] < self.nclass:
            self.confusion_matrix[:cfm.shape[0], :cfm.shape[1]] += cfm
        elif cfm.shape[0] > self.nclass:
            self.confusion_matrix += cfm[:self.nclass, :self.nclass]
        else:
            self.confusion_matrix += cfm

    def update(self, preds, labels):
        nclass = self.nclass
        preds = preds.detach().argmax(dim=1).reshape(-1)
        labels = labels.detach().reshape(-1)
        mask = (labels != self.ignore_index)
        for i in range(nclass):
            for j in range(nclass):
                self.confusion_matrix[i, j] += ((preds[mask] == i) & (labels[mask] == j)).sum().item() * 1e-6
                
    def to_dict(self, prefix=""):
        confusion_matrix = self.confusion_matrix.cpu().numpy().astype(float)
        m_dict = {
            f"{prefix} acc": (confusion_matrix.diagonal().sum() / confusion_matrix.sum()),
            f"{prefix} mf1": (2 * confusion_matrix.diagonal().sum() / (confusion_matrix.sum() + confusion_matrix.diagonal().sum() + 1e-6)),
        }
        
        C = confusion_matrix.shape[0]
        ious= []
        for i in range(C):
            iou = (confusion_matrix[i, i].item() / (confusion_matrix[i, :].sum() + confusion_matrix[:, i].sum() - confusion_matrix[i, i] + 1e-6))
            m_dict[f"{prefix} iou_{self.id2label[i]}"] = iou
            ious.append(iou)
        m_dict[f"{prefix} miou"] = sum(ious) / len(ious)
        m_dict[f"{prefix} confusion_matrix"] = str(confusion_matrix.tolist())
        return str(m_dict)

    @property
    def miou(self):
        confusion_matrix = self.confusion_matrix.cpu().numpy().astype(float)
        
        C = confusion_matrix.shape[0]
        ious= []
        for i in range(C):
            iou = (confusion_matrix[i, i].item() / (confusion_matrix[i, :].sum() + confusion_matrix[:, i].sum() - confusion_matrix[i, i] + 1e-6))
            
            ious.append(iou)
        return sum(ious) / len(ious)
        
    def reset(self):
        self.confusion_matrix.zero_()
    
    def sync(self):
        if dist.is_initialized():
            dist.barrier()
            dist.all_reduce(self.confusion_matrix)