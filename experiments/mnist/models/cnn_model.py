"""
CNN Model - PyTorch Implementation
Replicates the All_CNN_C architecture from the original TensorFlow code
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class AllCNN_C(nn.Module):
    """
    All-CNN-C architecture matching the original TensorFlow implementation.

    Architecture:
    - Conv2D(hidden1_units, 3x3, stride=1) + Tanh
    - Conv2D(hidden1_units, 3x3, stride=2) + Tanh
    - Conv2D(hidden2_units, 3x3, stride=1) + Tanh
    - Conv2D(hidden2_units, 3x3, stride=2) + Tanh
    - Conv2D(hidden3_units, 3x3, stride=1) + Tanh
    - Conv2D(num_classes, 1x1, stride=1) + Tanh
    - Global Average Pooling
    - Linear layer (if needed)
    """

    def __init__(
        self,
        input_channels=1,
        num_classes=10,
        hidden1_units=8,
        hidden2_units=8,
        hidden3_units=8,
        weight_decay=0.001,
    ):
        super(AllCNN_C, self).__init__()

        self.input_channels = input_channels
        self.num_classes = num_classes
        self.weight_decay = weight_decay

        # Layer 1a: Conv2D(hidden1_units, 3x3, stride=1) + Tanh
        self.h1_a_conv = nn.Conv2d(
            input_channels, hidden1_units, kernel_size=3, stride=1, padding=0
        )

        # Layer 1c: Conv2D(hidden1_units, 3x3, stride=2) + Tanh
        self.h1_c_conv = nn.Conv2d(
            hidden1_units, hidden1_units, kernel_size=3, stride=2, padding=0
        )

        # Layer 2a: Conv2D(hidden2_units, 3x3, stride=1) + Tanh
        self.h2_a_conv = nn.Conv2d(
            hidden1_units, hidden2_units, kernel_size=3, stride=1, padding=0
        )

        # Layer 2c: Conv2D(hidden2_units, 3x3, stride=2) + Tanh
        self.h2_c_conv = nn.Conv2d(
            hidden2_units, hidden2_units, kernel_size=3, stride=2, padding=0
        )

        # Layer 3a: Conv2D(hidden3_units, 3x3, stride=1) + Tanh
        self.h3_a_conv = nn.Conv2d(
            hidden2_units, hidden3_units, kernel_size=3, stride=1, padding=0
        )

        # Layer 3c: Conv2D(num_classes, 1x1, stride=1) + Tanh
        self.h3_c_conv = nn.Conv2d(
            hidden3_units, num_classes, kernel_size=1, stride=1, padding=0
        )

        # Initialize weights using Xavier/He initialization similar to TensorFlow
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using similar scheme as TensorFlow version."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Use He initialization for conv layers
                fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
                std = math.sqrt(2.0 / fan_in)
                m.weight.data.normal_(0, std)
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x):
        """Forward pass through the network."""
        # Layer 1a: Conv2D + Tanh
        x = torch.tanh(self.h1_a_conv(x))

        # Layer 1c: Conv2D + Tanh (stride=2)
        x = torch.tanh(self.h1_c_conv(x))

        # Layer 2a: Conv2D + Tanh
        x = torch.tanh(self.h2_a_conv(x))

        # Layer 2c: Conv2D + Tanh (stride=2)
        x = torch.tanh(self.h2_c_conv(x))

        # Layer 3a: Conv2D + Tanh
        x = torch.tanh(self.h3_a_conv(x))

        # Layer 3c: Conv2D + Tanh (1x1 conv to num_classes)
        x = torch.tanh(self.h3_c_conv(x))

        # Global Average Pooling (equivalent to tf.reduce_mean over spatial dimensions)
        x = torch.mean(x, dim=[2, 3])  # Average over height and width

        return x

    def get_num_parameters(self):
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FairCNN(AllCNN_C):
    """
    Fair CNN with fairness constraints using Primal-Dual algorithm.
    Uses tolerance-based inequality constraints.
    """

    def __init__(
        self,
        input_channels=1,
        num_classes=10,
        hidden1_units=8,
        hidden2_units=8,
        hidden3_units=8,
        weight_decay=0.001,
        dual_lr=0.01,
        tolerance_epsilon=0.01,
    ):
        super(FairCNN, self).__init__(
            input_channels,
            num_classes,
            hidden1_units,
            hidden2_units,
            hidden3_units,
            weight_decay,
        )

        # Dual variables (拉格朗日乘数) - 单个约束保护少数类
        self.dual_lr = dual_lr
        self.tolerance_epsilon = tolerance_epsilon  # 容差参数 ε

        # 单个对偶变量对应单个约束：L_minority - L̄ ≤ ε
        # For inequality constraints, dual variables must be non-negative
        self.register_buffer(
            "mu_minority", torch.tensor(0.0)
        )  # μ ≥ 0 for constraint L_minority - L̄ ≤ ε

        # Track minority class loss for monitoring
        self.register_buffer("minority_loss", torch.tensor(0.0))

    def compute_minority_class_loss(self, outputs, labels, minority_class=0):
        """
        Compute loss for minority class only.

        Args:
            outputs: Model outputs [batch_size, num_classes]
            labels: True labels [batch_size]
            minority_class: Class ID of the minority class

        Returns:
            minority_loss: Loss for minority class
        """
        minority_mask = labels == minority_class
        if minority_mask.sum() == 0:
            return torch.tensor(0.0, device=outputs.device)

        minority_outputs = outputs[minority_mask]
        minority_labels = labels[minority_mask]
        return F.cross_entropy(minority_outputs, minority_labels)

    def compute_fairness_constraints(self, minority_loss, total_classification_loss):
        """
        Compute fairness constraint violations with tolerance.
        Focus on protecting the minority class (digit 0).

        Args:
            minority_loss: Loss for minority class (digit 0)
            total_classification_loss: Total classification loss (L̄ = target function)

        Returns:
            constraint: Single constraint g = L_minority - L̄ - ε
        """
        L_minority = minority_loss
        L_bar = total_classification_loss  # 目标函数：所有训练数据的平均loss

        # 单个约束：L_minority - L̄ ≤ ε (保护少数类)
        g = L_minority - L_bar - self.tolerance_epsilon

        return g

    def compute_lagrangian_loss(self, classification_loss, minority_loss):
        """
        Compute the Lagrangian loss function.

        L(θ, μ) = L_classification(θ) + μ * g

        where g = L_minority - L̄ - ε, and L̄ = L_classification(θ) is the target function

        Args:
            classification_loss: Standard classification loss (L̄ = target function)
            minority_loss: Loss for minority class (digit 0)

        Returns:
            lagrangian_loss: Total Lagrangian loss
            constraint: Single constraint violation g
        """
        g = self.compute_fairness_constraints(minority_loss, classification_loss)

        # Lagrangian: L_classification + μ * g
        lagrangian_loss = classification_loss + self.mu_minority * g

        return lagrangian_loss, g

    def update_dual_variables(self, constraint):
        """
        Update dual variables using gradient ascent for inequality constraints.

        For inequality constraint g ≤ 0, dual variable must satisfy μ ≥ 0.

        μ^{t+1} = max(0, μ^t + β × g)

        Args:
            constraint: Single constraint violation g
        """
        g = constraint

        with torch.no_grad():
            # Update dual variable with gradient ascent
            self.mu_minority += self.dual_lr * g

            # For inequality constraints, dual variable must be non-negative
            # Clip to ensure μ ≥ 0 and prevent it from growing too large
            self.mu_minority.clamp_(0.0, 10.0)  # μ ≥ 0

    def get_dual_variables(self):
        """Get current dual variable values."""
        return self.mu_minority.item()

    def get_constraint_violations(self, total_classification_loss):
        """Get current constraint violations."""
        L_minority = self.minority_loss.item()
        L_bar = total_classification_loss
        g = L_minority - L_bar - self.tolerance_epsilon
        return g

    def fix_dual_variables(self):
        """Fix dual variables to prevent further updates."""
        self.mu_minority.requires_grad_(False)

    def forward_with_fairness(self, x, labels, group_masks=None):
        """
        Forward pass with fairness computation.
        Now uses single constraint for minority class protection.

        Args:
            x: Input tensor
            labels: True labels
            group_masks: Not used anymore (for compatibility)

        Returns:
            outputs: Model predictions
            lagrangian_loss: Total loss for training
            minority_loss: Loss for minority class (digit 0)
            constraint: Single constraint violation
        """
        outputs = self.forward(x)

        # Compute classification loss
        classification_loss = F.cross_entropy(outputs, labels)

        # Compute minority class loss (digit 0)
        minority_loss = self.compute_minority_class_loss(
            outputs, labels, minority_class=0
        )

        # Compute Lagrangian loss with single constraint
        lagrangian_loss, constraint = self.compute_lagrangian_loss(
            classification_loss, minority_loss
        )

        return outputs, lagrangian_loss, minority_loss, constraint


def create_fair_model(
    input_channels=1,
    num_classes=10,
    hidden1_units=8,
    hidden2_units=8,
    hidden3_units=8,
    weight_decay=0.001,
    dual_lr=0.01,
    tolerance_epsilon=0.01,
):
    """Create and return the Fair CNN model with tolerance constraints."""
    model = FairCNN(
        input_channels=input_channels,
        num_classes=num_classes,
        hidden1_units=hidden1_units,
        hidden2_units=hidden2_units,
        hidden3_units=hidden3_units,
        weight_decay=weight_decay,
        dual_lr=dual_lr,
        tolerance_epsilon=tolerance_epsilon,
    )

    print(f"Fair CNN model created with {model.get_num_parameters():,} parameters")
    print(f"Dual learning rate: {dual_lr}")
    print(f"Tolerance epsilon: {tolerance_epsilon}")
    return model


def create_model(
    input_channels=1,
    num_classes=10,
    hidden1_units=8,
    hidden2_units=8,
    hidden3_units=8,
    weight_decay=0.001,
):
    """Create and return the standard CNN model."""
    model = AllCNN_C(
        input_channels=input_channels,
        num_classes=num_classes,
        hidden1_units=hidden1_units,
        hidden2_units=hidden2_units,
        hidden3_units=hidden3_units,
        weight_decay=weight_decay,
    )

    print(f"Model created with {model.get_num_parameters():,} parameters")
    return model
