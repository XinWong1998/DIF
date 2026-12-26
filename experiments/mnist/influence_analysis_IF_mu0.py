#!/usr/bin/env python3
"""Evaluate a fixed-multiplier IF baseline on the same leave-one-out samples."""
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
from models.cnn_model import FairCNN
from checkpoint_io import load_checkpoint_file
from scipy.optimize import fmin_ncg

# Hyperparameters (should match training script)
TARGET_CLASS = 0  # Digit 0 as minority class
BATCH_SIZE = 500
TOLERANCE_EPSILON = 0.01

# Override dual variable μ (set to None to keep checkpoint value)
MU_OVERRIDE = 0.045
# Damping factor for inverse Hessian-vector product (set None to use default 0.02)
DAMPING = 0.06


def load_mnist_data():
    """Load MNIST data from data_assignments/."""
    print("Loading MNIST data from data_assignments/...")

    # Load data
    train_images = np.load("data_assignments/train_images_imbalanced.npy")
    train_labels = np.load("data_assignments/train_labels_imbalanced.npy")
    val_images = np.load("data_assignments/val_images.npy")
    val_labels = np.load("data_assignments/val_labels.npy")
    test_images = np.load("data_assignments/test_images.npy")
    test_labels = np.load("data_assignments/test_labels.npy")

    # Convert to tensors
    # Data is already in (N, H, W, C) format, convert to (N, C, H, W)
    train_images = torch.FloatTensor(train_images).permute(
        0, 3, 1, 2
    )  # (N, H, W, C) -> (N, C, H, W)
    train_labels = torch.LongTensor(train_labels)
    val_images = torch.FloatTensor(val_images).permute(0, 3, 1, 2)
    val_labels = torch.LongTensor(val_labels)
    test_images = torch.FloatTensor(test_images).permute(0, 3, 1, 2)
    test_labels = torch.LongTensor(test_labels)

    return (
        train_images,
        train_labels,
        val_images,
        val_labels,
        test_images,
        test_labels,
    )


def load_model_from_checkpoint(checkpoint_path):
    """Load model from checkpoint."""
    print(f"Loading checkpoint from: {checkpoint_path}")

    # Load checkpoint
    checkpoint = load_checkpoint_file(
        checkpoint_path, map_location="cuda" if torch.cuda.is_available() else "cpu"
    )

    # Extract configuration
    config = checkpoint["config"]
    dual_variables = checkpoint["dual_variables"]
    history = checkpoint.get("history", [])

    print(f"Loaded configuration:")
    print(f"  Target class: {config['target_class']}")
    print(f"  Reduction factor: {config['reduction_factor']}")
    print(f"  Tolerance epsilon: {config['tolerance_epsilon']}")
    print(f"  Original dual variable: μ = {dual_variables['mu_minority']:.6f}")

    # Create model with same architecture
    model = FairCNN(
        input_channels=1,
        num_classes=10,
        hidden1_units=8,
        hidden2_units=8,
        hidden3_units=8,
        weight_decay=0.001,
        dual_lr=config["dual_lr"],
        tolerance_epsilon=config["tolerance_epsilon"],
    )

    # Load model state
    model.load_state_dict(checkpoint["model_state_dict"])

    # Optionally override dual variable μ (e.g., set to 0 to ignore fairness constraint)
    if MU_OVERRIDE is not None:
        model.mu_minority.data = torch.tensor(
            MU_OVERRIDE, device=model.mu_minority.device
        )
        print(f"**OVERRIDING μ -> {MU_OVERRIDE:.6f}**")
    else:
        print("**Keeping μ from checkpoint**")

    print(f"Model loaded successfully!")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Current dual variable: μ = {model.mu_minority.item():.6f}")

    return model, config, dual_variables, history


def hessian_vector_product_pytorch(model, loss_fn, data, labels, v, device):
    """
    PyTorch版本的Hessian向量积计算
    """
    model.train()

    # 计算损失
    outputs = model(data)
    loss = loss_fn(outputs, labels)

    # 第一次反向传播：计算梯度
    grads = torch.autograd.grad(
        loss, model.parameters(), create_graph=True, retain_graph=True
    )

    # 计算梯度与向量的元素乘积
    grad_vector = torch.cat([g.flatten() for g in grads])
    v_dot_grad = torch.dot(v, grad_vector)

    # 第二次反向传播：计算Hessian向量积
    hvp = torch.autograd.grad(
        v_dot_grad, model.parameters(), create_graph=False, retain_graph=False
    )

    return torch.cat([h.flatten() for h in hvp])


def lagrangian_loss_fn(model, outputs, labels, target_class=0, tolerance_epsilon=0.01):
    """
    计算拉格朗日损失函数
    当 μ=0 时，这就是纯粹的分类损失
    """
    # 分类损失
    classification_loss = F.cross_entropy(outputs, labels)

    # 少数类损失
    minority_mask = labels == target_class
    if minority_mask.sum() == 0:
        minority_loss = torch.tensor(0.0, device=outputs.device)
    else:
        minority_outputs = outputs[minority_mask]
        minority_labels = labels[minority_mask]
        minority_loss = F.cross_entropy(minority_outputs, minority_labels)

    # 约束
    constraint = minority_loss - classification_loss - tolerance_epsilon

    # 拉格朗日损失 (当 μ=0 时，这就是 classification_loss)
    lagrangian_loss = classification_loss + model.mu_minority * constraint

    return lagrangian_loss


def minibatch_hessian_vector_product(
    model,
    v,
    train_data,
    train_labels,
    device,
    target_class=0,
    tolerance_epsilon=0.01,
    damping=0.0,
    batch_size=100,
):
    """
    使用mini-batch计算Hessian向量积
    """
    model.train()
    hessian_vector_val = None
    total_samples = 0

    # 创建mini-batch
    num_samples = len(train_data)
    num_batches_total = (num_samples + batch_size - 1) // batch_size

    for batch_idx in range(num_batches_total):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, num_samples)

        batch_data = train_data[start_idx:end_idx].to(device)
        batch_labels = train_labels[start_idx:end_idx].to(device)
        batch_size_actual = len(batch_data)

        # 计算拉格朗日损失
        outputs = model(batch_data)
        loss = lagrangian_loss_fn(
            model, outputs, batch_labels, target_class, tolerance_epsilon
        )

        # 计算Hessian向量积
        hvp_batch = hessian_vector_product_pytorch(
            model, lambda x, y: loss, batch_data, batch_labels, v, device
        )

        if hessian_vector_val is None:
            hessian_vector_val = hvp_batch * batch_size_actual  # 按样本数量加权
        else:
            hessian_vector_val += hvp_batch * batch_size_actual  # 按样本数量加权

        total_samples += batch_size_actual

    # 按总样本数量平均化
    hessian_vector_val = hessian_vector_val / total_samples

    # 添加damping
    hessian_vector_val = hessian_vector_val + damping * v

    return hessian_vector_val


def get_inverse_hvp_cg_pytorch(
    model,
    v,
    train_data,
    train_labels,
    device,
    target_class=0,
    tolerance_epsilon=0.01,
    damping=0.0,
    maxiter=15,
    avextol=1e-3,
    cg_seed=42,
    verbose=True,
):
    """
    使用共轭梯度法求解 H^(-1)v
    """
    if verbose:
        print(f"[CG] Starting CG with seed: {cg_seed}")
        print(f"[CG] Input vector norm: {torch.norm(v):.2e}")

    # 设置随机种子
    torch.manual_seed(cg_seed)
    np.random.seed(cg_seed)

    def fmin_loss_fn(x):
        """CG优化的目标函数"""
        x_tensor = torch.tensor(x, device=device, dtype=v.dtype)
        hessian_vector_val = minibatch_hessian_vector_product(
            model,
            x_tensor,
            train_data,
            train_labels,
            device,
            target_class,
            tolerance_epsilon,
            damping,
        )
        return (
            0.5 * torch.dot(hessian_vector_val, x_tensor).item()
            - torch.dot(v, x_tensor).item()
        )

    def fmin_grad_fn(x):
        """CG优化的梯度函数"""
        x_tensor = torch.tensor(x, device=device, dtype=v.dtype)
        hessian_vector_val = minibatch_hessian_vector_product(
            model,
            x_tensor,
            train_data,
            train_labels,
            device,
            target_class,
            tolerance_epsilon,
            damping,
        )
        grad = (hessian_vector_val - v).detach().cpu().numpy()

        # 梯度裁剪防止爆炸
        grad_norm = np.linalg.norm(grad)
        max_grad_norm = 1e4  # 设置最大梯度范数
        if grad_norm > max_grad_norm:
            grad = grad * max_grad_norm / grad_norm
            if verbose:
                print(
                    f"[CG] Gradient clipped: {grad_norm:.2e} -> {np.linalg.norm(grad):.2e}"
                )

        return grad

    def fmin_hvp_fn(x, p):
        """CG优化的Hessian向量积函数"""
        p_tensor = torch.tensor(p, device=device, dtype=v.dtype)
        return (
            minibatch_hessian_vector_product(
                model,
                p_tensor,
                train_data,
                train_labels,
                device,
                target_class,
                tolerance_epsilon,
                damping,
            )
            .detach()
            .cpu()
            .numpy()
        )

    # 添加CG回调函数显示进度（类似TensorFlow版本）
    def cg_callback(x):
        if verbose:
            # 计算当前函数值
            function_value = fmin_loss_fn(x)

            # 计算Hessian-vector product用于分解
            x_tensor = torch.tensor(x, device=device, dtype=v.dtype)
            hessian_vector_val = minibatch_hessian_vector_product(
                model,
                x_tensor,
                train_data,
                train_labels,
                device,
                target_class,
                tolerance_epsilon,
                damping,
            )
            hessian_vector_np = hessian_vector_val.detach().cpu().numpy()

            # 分解函数值
            quad_term = 0.5 * np.dot(hessian_vector_np, x)
            lin_term = -np.dot(v.detach().cpu().numpy(), x)

            print(f"Function value: {function_value:.8f}")
            print(f"Split function value: {quad_term:.8f}, {lin_term:.8f}")
            print(f"Current ||x||: {np.linalg.norm(x):.2e}")

    # 使用scipy的fmin_ncg
    try:
        if verbose:
            print(
                f"[CG] Starting CG optimization (max {maxiter} iterations, tol={avextol})"
            )
            print(f"[CG] Damping: {damping}")

        # 对于大 damping，使用更保守的参数
        if damping > 0.1:
            maxiter = min(maxiter, 30)  # 减少迭代次数
            avextol = max(avextol, 1e-1)  # 放宽容差
            if verbose:
                print(
                    f"[CG] Large damping detected, using conservative parameters: maxiter={maxiter}, avextol={avextol}"
                )

        result = fmin_ncg(
            f=fmin_loss_fn,
            x0=v.detach().cpu().numpy(),
            fprime=fmin_grad_fn,
            fhess_p=fmin_hvp_fn,
            callback=cg_callback,
            avextol=avextol,
            maxiter=maxiter,
        )

        if verbose:
            print("[CG] Solver finished")
            print(f"[CG] Final result norm: {np.linalg.norm(result):.2e}")

        # 检查结果是否合理
        result_norm = np.linalg.norm(result)
        if result_norm > 1e6:
            if verbose:
                print(
                    f"[CG] WARNING: Large result norm {result_norm:.2e}, may be unstable"
                )
            # 对结果进行裁剪
            result = result * min(1e6 / result_norm, 1.0)
            if verbose:
                print(f"[CG] Result clipped to norm: {np.linalg.norm(result):.2e}")

        return torch.tensor(result, device=device, dtype=v.dtype)

    except Exception as e:
        if verbose:
            print(f"[CG] CG failed with error: {e}")
            print("[CG] Trying with more relaxed parameters...")

        # 使用更宽松的参数重试
        try:
            result = fmin_ncg(
                f=fmin_loss_fn,
                x0=v.detach().cpu().numpy(),
                fprime=fmin_grad_fn,
                fhess_p=fmin_hvp_fn,
                callback=cg_callback,
                avextol=1e-1,  # 更宽松的容差
                maxiter=50,  # 减少迭代次数
            )

            if verbose:
                print("[CG] Solver finished with fallback parameters")

            return torch.tensor(result, device=device, dtype=v.dtype)

        except Exception as e2:
            if verbose:
                print(f"[CG] CG failed even with fallback parameters: {e2}")
            raise e2


def compute_influence_mu0(
    model,
    train_images,
    train_labels,
    test_loader,
    train_indices,
    test_id=2488,
    device="cuda",
):
    """
    计算 μ=0 时指定训练样本的影响函数

    影响函数公式 (fixed multiplier):
    ΔL_test ≈ ∇_θ L_test_classification^T * H_classification^(-1) * ∇_θ L_train_classification / N

    注意：当 μ=0 时，Lagrangian loss 就是 classification loss
    """
    print("=" * 60)
    print("COMPUTING FIXED-MULTIPLIER INFLUENCE")
    print("=" * 60)
    print(
        f"Formula: ΔL_test ≈ ∇_θ L_test^T * H_classification^(-1) * ∇_θ L_train_classification / N"
    )
    print(f"μ = {model.mu_minority.item():.6f}")
    print("=" * 60)

    # 找到test_id=2488
    print(f"\nLocating test sample ID={test_id}...")
    test_sample = test_loader.dataset.tensors[0][test_id : test_id + 1].to(device)
    test_label = test_loader.dataset.tensors[1][test_id : test_id + 1].to(device)
    print(f"Found target sample: ID={test_id}, Label={test_label.item()}")

    # Step 1: 计算 ∇_θ L_test_classification
    print("\nStep 1: Computing test point classification loss gradient...")
    model.eval()

    test_outputs = model(test_sample)
    test_classification_loss = F.cross_entropy(test_outputs, test_label)

    test_grad = torch.autograd.grad(
        test_classification_loss,
        model.parameters(),
        create_graph=True,
        retain_graph=True,
    )
    test_grad_vector = torch.cat([g.flatten() for g in test_grad])

    print(f"Test classification gradient norm: {torch.norm(test_grad_vector):.2e}")

    # Step 2: 计算 H_classification^(-1) * ∇_θ L_test_classification
    # 当 μ=0 时，H_lagrangian = H_classification
    print(
        "\nStep 2: Computing inverse Hessian-vector product (fixed multiplier)..."
    )
    damping = 0.02 if DAMPING is None else DAMPING
    inverse_hvp = get_inverse_hvp_cg_pytorch(
        model,
        test_grad_vector,
        train_images,
        train_labels,
        device,
        target_class=TARGET_CLASS,
        tolerance_epsilon=TOLERANCE_EPSILON,
        damping=damping,
        cg_seed=42,
        verbose=True,
    )

    print(f"Inverse Classification HVP norm: {torch.norm(inverse_hvp):.2e}")

    # 检查数值稳定性
    if torch.norm(inverse_hvp) > 1e6:
        print("WARNING: Inverse HVP norm is very large, results may be unstable!")

    # Step 3: 计算指定训练样本的影响
    print(
        f"\nStep 3: Computing influence for {len(train_indices)} specified training samples..."
    )
    print(
        f"Using μ = {model.mu_minority.item():.6f}, weight factor (1-μ)/N = {(1-model.mu_minority.item())/len(train_images):.6e}"
    )

    influence_values = []
    train_sample_indices = []

    # 使用mini-batch处理以提高效率
    batch_size = 100
    num_batches = (len(train_indices) + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(train_indices))

        if batch_idx % 10 == 0:
            print(
                f"  Processing batch {batch_idx+1}/{num_batches} (samples {start_idx}-{end_idx-1})"
            )

        batch_indices = train_indices[start_idx:end_idx]

        for idx in batch_indices:
            # 计算单个训练样本的梯度
            sample = train_images[idx : idx + 1].to(device)
            label = train_labels[idx : idx + 1].to(device)

            outputs = model(sample)
            # 使用 classification loss (当 μ=0 时，lagrangian_loss = classification_loss)
            classification_loss = F.cross_entropy(outputs, label)

            train_grad = torch.autograd.grad(
                classification_loss,
                model.parameters(),
                create_graph=False,
                retain_graph=False,
            )
            train_grad_vector = torch.cat([g.flatten() for g in train_grad])

            # 计算影响值: ∇_θ L_test^T * H^(-1) * ∇_θ L_train / N
            # 注意：使用 (1-μ)/N 作为权重因子
            mu_value = model.mu_minority.item()
            influence = (
                torch.dot(inverse_hvp, train_grad_vector)
                * (1 - mu_value)
                / len(train_images)
            )

            # 数值稳定性检查：如果影响值过大，进行截断
            influence_value = influence.item()
            # if abs(influence_value) > 1e3:  # 如果影响值过大
            #     print(f"  WARNING: Large influence value {influence_value:.2e} for sample {idx}, clipping to ±1e3")
            #     influence_value = np.clip(influence_value, -1e3, 1e3)

            influence_values.append(influence_value)
            train_sample_indices.append(idx)

    # 分析结果
    influence_array = np.array(influence_values)

    print(f"\nInfluence Analysis Results (fixed multiplier):")
    print(f"  Total samples analyzed: {len(influence_values)}")
    print(f"  Mean influence: {np.mean(influence_array):.6f}")
    print(f"  Std influence: {np.std(influence_array):.6f}")
    print(f"  Min influence: {np.min(influence_array):.6f}")
    print(f"  Max influence: {np.max(influence_array):.6f}")

    # 显示前10个
    print(f"\nTop 10 samples by absolute influence (fixed multiplier):")
    top_indices = np.argsort(np.abs(influence_array))[-10:][::-1]
    for i, idx in enumerate(top_indices):
        train_idx = train_sample_indices[idx]
        influence_val = influence_array[idx]
        influence_type = "helpful" if influence_val > 0 else "harmful"
        print(
            f"  {i+1:3d}. Sample {train_idx:4d}: influence = {influence_val:.6f} ({influence_type})"
        )

    return train_sample_indices, influence_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="checkpoints/simple_fair_model_checkpoint.pth"
    )
    args = parser.parse_args()
    """Main function."""
    print("=" * 60)
    print("Influence Analysis with fixed multiplier for Test_ID=2488")
    print("=" * 60)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    train_images, train_labels, val_images, val_labels, test_images, test_labels = (
        load_mnist_data()
    )

    # Create data loaders
    train_dataset = TensorDataset(train_images, train_labels)
    val_dataset = TensorDataset(val_images, val_labels)
    test_dataset = TensorDataset(test_images, test_labels)

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Load previous comparison results to get the 100 training sample indices
    comparison_file = "influence_retraining_comparison.npz"
    if not os.path.exists(comparison_file):
        print(f"Error: Previous comparison file not found: {comparison_file}")
        print("Please run rank_dif.py --mode comparison first.")
        return

    print(f"\nLoading previous comparison results from: {comparison_file}")
    previous_results = np.load(comparison_file)
    train_indices = previous_results["sample_indices"]
    actual_classification_changes = previous_results["actual_classification_changes"]
    actual_lagrangian_changes = previous_results["actual_lagrangian_changes"]
    original_predicted = previous_results["predicted_influences"]

    print(f"Loaded {len(train_indices)} training sample indices")
    print(f"Sample indices: {train_indices[:10]}... (showing first 10)")

    # Load model from checkpoint
    checkpoint_path = args.checkpoint
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint file not found: {checkpoint_path}")
        print("Please run the training script first.")
        return

    model, config, dual_variables, history = load_model_from_checkpoint(checkpoint_path)
    model = model.to(device)

    # Compute influence with μ=0
    print(f"\nComputing influence values with fixed multiplier...")
    sample_indices, predicted_influences_mu0 = compute_influence_mu0(
        model=model,
        train_images=train_images,
        train_labels=train_labels,
        test_loader=test_loader,
        train_indices=train_indices,
        test_id=2488,
        device=device,
    )

    # Compare with actual results
    print(f"\n{'='*60}")
    print(f"COMPARISON: Predicted (fixed multiplier) vs Actual")
    print(f"{'='*60}")

    predicted_array = np.array(predicted_influences_mu0)
    actual_class_array = np.array(actual_classification_changes)
    actual_lag_array = np.array(actual_lagrangian_changes)

    # 计算相关性
    classification_correlation = np.corrcoef(predicted_array, actual_class_array)[0, 1]
    lagrangian_correlation = np.corrcoef(predicted_array, actual_lag_array)[0, 1]

    # 计算平均绝对误差
    classification_mae = np.mean(np.abs(predicted_array - actual_class_array))
    lagrangian_mae = np.mean(np.abs(predicted_array - actual_lag_array))

    print(f"\nComparison with Classification Loss:")
    print(f"  Correlation: {classification_correlation:.4f}")
    print(f"  MAE: {classification_mae:.6f}")

    print(f"\nComparison with Lagrangian Loss:")
    print(f"  Correlation: {lagrangian_correlation:.4f}")
    print(f"  MAE: {lagrangian_mae:.6f}")

    # 显示详细比较
    print(f"\nDetailed comparison (first 20 samples):")
    print(
        f"{'Sample':<8} {'Pred(IF)':<12} {'Actual(Class)':<14} {'Actual(Lag)':<14} {'Orig Pred':<12}"
    )
    print(f"{'-'*70}")
    for i in range(min(20, len(sample_indices))):
        print(
            f"{sample_indices[i]:<8} {predicted_array[i]:<12.6f} {actual_class_array[i]:<14.6f} {actual_lag_array[i]:<14.6f} {original_predicted[i]:<12.6f}"
        )

    # 保存结果
    results_data = {
        "test_id": 2488,
        "mu_value": model.mu_minority.item(),
        "damping": DAMPING,
        "train_indices": sample_indices,
        "predicted_influences_mu0": predicted_influences_mu0,
        "actual_classification_changes": actual_classification_changes,
        "actual_lagrangian_changes": actual_lagrangian_changes,
        "original_predicted_influences": original_predicted,
        "classification_correlation": classification_correlation,
        "lagrangian_correlation": lagrangian_correlation,
        "classification_mae": classification_mae,
        "lagrangian_mae": lagrangian_mae,
    }

    output_file = "influence_retraining_comparison_mu0.npz"
    np.savez(output_file, **results_data)
    print(f"\nResults saved to: {output_file}")

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Model with μ={model.mu_minority.item():.6f}")
    print(f"Test sample: ID=2488")
    print(f"Number of training samples analyzed: {len(train_indices)}")
    print(f"Classification correlation: {classification_correlation:.4f}")
    print(f"Lagrangian correlation: {lagrangian_correlation:.4f}")
    print(f"Classification MAE: {classification_mae:.6f}")
    print(f"Lagrangian MAE: {lagrangian_mae:.6f}")


if __name__ == "__main__":
    main()
