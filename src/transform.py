import albumentations as A

try:
    from albumentations.pytorch.transforms import ToTensorV2
except:
    from albumentations import ToTensorV2
    

class ToTensorV2(ToTensorV2):
    
    def apply_to_images(self, images, **params):
        images = super().apply_to_images(images, **params)
        images = images.float()
        return images
    
    def apply_to_mask(self, mask, **params):
        mask = super().apply_to_mask(mask, **params)
        mask = mask.long()
        return mask

def get_train_transform(crop_size=224, additional_targets={"depth": "image"}):
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.RandomGamma(p=0.2),
            A.OneOf(
                [
                    A.MotionBlur(p=0.2),
                    A.MedianBlur(p=0.1),
                    A.Blur(p=0.1),
                ],
                p=0.2,
            ),
            A.ShiftScaleRotate(
                shift_limit=0.0625, scale_limit=0.2, rotate_limit=15, p=0.2
            ),
            
            A.RandomResizedCrop((crop_size, crop_size), (0.5, 1.0), p=1),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], max_pixel_value=255.0, p=1.0),
            ToTensorV2(),
        ],
        additional_targets=additional_targets,
    )


def get_test_transform(crop_size=224, additional_targets={"depth": "image"}):
    return A.Compose(
        [
            A.Resize(crop_size, crop_size, p=1),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], max_pixel_value=255.0, p=1.0),
            ToTensorV2()
        ],
        additional_targets=additional_targets,
    )