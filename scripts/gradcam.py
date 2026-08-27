import torch
import torch.nn.functional as F
import numpy as np

class GradCAM:
    """
    Grad-CAM for the Siamese classifier's post-disaster branch.
    Hooks the last conv block of the shared ResNet encoder.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, pre_img, post_img, class_idx=None):
        """
        pre_img, post_img: tensors, shape (1, 3, H, W), already normalized, on correct device
        class_idx: which class to explain. If None, uses the model's predicted class.
        Returns: heatmap (H, W) numpy array, values 0-1, and the predicted class index
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass — this triggers the forward hook and stores activations
        # from the LAST call to target_layer, which happens during the post_img
        # pass since post is called second inside model.forward()
        output = self.model(pre_img, post_img)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        score = output[0, class_idx]
        score.backward()

        # gradients/activations shape: (1, C, h, w)
        gradients = self.gradients[0]      # (C, h, w)
        activations = self.activations[0]  # (C, h, w)

        weights = gradients.mean(dim=(1, 2))  # (C,) — global average pool of gradients

        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for c in range(activations.shape[0]):
            cam += weights[c] * activations[c]

        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        cam_np = cam.cpu().numpy()
        return cam_np, class_idx