# Adapted from PIDNet and HRNet-Semantic-Segmentation.
import random

import cv2
import numpy as np

EDGE_TRIM = 6


def boundaries(label, edge_size=4):
    edge = cv2.Canny(label, 0.1, 0.2)
    edge[:EDGE_TRIM] = edge[-EDGE_TRIM:] = 0
    edge[:, :EDGE_TRIM] = edge[:, -EDGE_TRIM:] = 0
    return (cv2.dilate(edge, np.ones((edge_size, edge_size), np.uint8)) > 50).astype(np.float32)


class Augmentations:
    def _apply_color_jitter(self, image):
        cfg = self.color_jitter_cfg
        if cfg is None:
            return image

        img = image.astype(np.float32) / 255.0

        if cfg.get("brightness", 0.0) > 0:
            delta = np.random.uniform(-cfg["brightness"], cfg["brightness"])
            img = img * (1.0 + delta)

        if cfg.get("contrast", 0.0) > 0:
            delta = np.random.uniform(-cfg["contrast"], cfg["contrast"])
            mean = img.mean(axis=(0, 1), keepdims=True)
            img = (img - mean) * (1.0 + delta) + mean

        img = np.clip(img, 0.0, 1.0)

        if cfg.get("saturation", 0.0) > 0:
            delta = np.random.uniform(-cfg["saturation"], cfg["saturation"])
            hsv = cv2.cvtColor((img * 255.0).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + delta), 0.0, 255.0)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0

        return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)

    def random_rotate_image(self, image, label, edge=None, angle_range=15):
        """Rotate the image, mask and boundary target together."""
        angle = random.uniform(-angle_range, angle_range)


        if image.ndim == 3 and image.shape[0] == 3:
            # (C, H, W) format
            image = image.transpose((1, 2, 0))  # -> (H, W, C)
            need_transpose_back = True
        else:
            need_transpose_back = False

        h, w = image.shape[:2]
        center = (w / 2, h / 2)


        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)


        rotated_image = cv2.warpAffine(
            image, rotation_matrix, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101
        )


        rotated_label = cv2.warpAffine(
            label, rotation_matrix, (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=self.ignore_label
        )


        rotated_edge = None
        if edge is not None:
            rotated_edge = cv2.warpAffine(
                edge, rotation_matrix, (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

        if need_transpose_back:
            rotated_image = rotated_image.transpose((2, 0, 1))

        return rotated_image, rotated_label, rotated_edge

    def random_scale_image(self, image, label, edge=None, scale_range=(0.8, 1.2)):
        """Scale the sample, then crop or pad to its original size."""
        scale = random.uniform(scale_range[0], scale_range[1])


        if image.ndim == 3 and image.shape[0] == 3:
            # (C, H, W) format
            image = image.transpose((1, 2, 0))
            need_transpose_back = True
        else:
            need_transpose_back = False

        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)


        scaled_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        scaled_label = cv2.resize(label, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        scaled_edge = None
        if edge is not None:
            scaled_edge = cv2.resize(edge, (new_w, new_h), interpolation=cv2.INTER_NEAREST)


        if scale > 1.0:
            # Crop
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            scaled_image = scaled_image[start_h:start_h+h, start_w:start_w+w]
            scaled_label = scaled_label[start_h:start_h+h, start_w:start_w+w]
            if scaled_edge is not None:
                scaled_edge = scaled_edge[start_h:start_h+h, start_w:start_w+w]
        else:
            # Pad
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            if image.ndim == 3:
                scaled_image = cv2.copyMakeBorder(
                    scaled_image, pad_h, h-new_h-pad_h, pad_w, w-new_w-pad_w,
                    cv2.BORDER_REFLECT_101
                )
            scaled_label = cv2.copyMakeBorder(
                scaled_label, pad_h, h-new_h-pad_h, pad_w, w-new_w-pad_w,
                cv2.BORDER_CONSTANT, value=self.ignore_label
            )
            if scaled_edge is not None:
                scaled_edge = cv2.copyMakeBorder(
                    scaled_edge, pad_h, h-new_h-pad_h, pad_w, w-new_w-pad_w,
                    cv2.BORDER_CONSTANT, value=0
                )

        if need_transpose_back:
            scaled_image = scaled_image.transpose((2, 0, 1))

        return scaled_image, scaled_label, scaled_edge

    def copy_paste_augmentation(self, image, label, edge=None, target_classes=None, class_frequencies=None, edge_size=4):
        """Paste a connected component of a rare class and regenerate boundaries."""
        if target_classes is None or len(target_classes) == 0:
            return image, label, edge


        if image.ndim == 3 and image.shape[0] == 3:
            image = image.transpose((1, 2, 0))
            need_transpose_back = True
        else:
            need_transpose_back = False

        h, w = image.shape[:2]


        for cls in target_classes:

            mask = (label == cls)
            if not mask.any():
                continue



            if class_frequencies is not None and cls < len(class_frequencies):

                freq = class_frequencies[cls]

                adaptive_prob = min(0.9, np.exp(-freq * 5))
            else:
                adaptive_prob = self.copy_paste_prob

            if random.random() > adaptive_prob:
                continue


            mask_uint8 = mask.astype(np.uint8)
            num_labels, labels_im = cv2.connectedComponents(mask_uint8)

            if num_labels <= 1:
                continue


            component_id = random.randint(1, num_labels - 1)
            component_mask = (labels_im == component_id)


            coords = np.argwhere(component_mask)
            if len(coords) == 0:
                continue

            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)


            region_h = y_max - y_min + 1
            region_w = x_max - x_min + 1


            max_y = max(0, h - region_h)
            max_x = max(0, w - region_w)

            if max_y == 0 or max_x == 0:
                continue

            paste_y = random.randint(0, max_y)
            paste_x = random.randint(0, max_x)


            region_mask = component_mask[y_min:y_max+1, x_min:x_max+1]
            region_image = image[y_min:y_max+1, x_min:x_max+1].copy()
            region_label = label[y_min:y_max+1, x_min:x_max+1].copy()


            paste_area_image = image[paste_y:paste_y+region_h, paste_x:paste_x+region_w]
            paste_area_label = label[paste_y:paste_y+region_h, paste_x:paste_x+region_w]


            paste_area_image[region_mask] = region_image[region_mask]
            paste_area_label[region_mask] = region_label[region_mask]

            image[paste_y:paste_y+region_h, paste_x:paste_x+region_w] = paste_area_image
            label[paste_y:paste_y+region_h, paste_x:paste_x+region_w] = paste_area_label



        new_edge = cv2.Canny(label, 0.1, 0.2)
        kernel = np.ones((edge_size, edge_size), np.uint8)
        new_edge = new_edge[EDGE_TRIM:-EDGE_TRIM, EDGE_TRIM:-EDGE_TRIM]
        new_edge = np.pad(new_edge, ((EDGE_TRIM, EDGE_TRIM), (EDGE_TRIM, EDGE_TRIM)), mode='constant')
        new_edge = (cv2.dilate(new_edge, kernel, iterations=1) > 50) * 1.0
        edge = new_edge

        if need_transpose_back:
            image = image.transpose((2, 0, 1))

        return image, label, edge
