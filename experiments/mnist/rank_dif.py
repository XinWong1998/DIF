#!/usr/bin/env python3
"""
Influence Analysis Script
- Loads trained model from checkpoint
- Loads data from data_assignments/
- Computes influence function for test_id=2488
- Analyzes which training samples most influence the test prediction
"""
# python rank_dif.py --mode topk --top-k 5000 --topk-output top5000_influential.npz


# python rank_dif.py --mode retrain_topk --remove-top-k 100 --use-precomputed-topk --topk-input top500_influential.npz --retrain-epochs 30000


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


def create_data_loaders(
    train_images, train_labels, val_images, val_labels, test_images, test_labels
):
    """Create data loaders."""
    train_dataset = TensorDataset(train_images, train_labels)
    val_dataset = TensorDataset(val_images, val_labels)
    test_dataset = TensorDataset(test_images, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader


def compute_minority_class_loss(outputs, labels, minority_class=0):
    """Compute loss for minority class only."""
    minority_mask = labels == minority_class
    if minority_mask.sum() == 0:
        return torch.tensor(0.0, device=outputs.device)

    minority_outputs = outputs[minority_mask]
    minority_labels = labels[minority_mask]
    return F.cross_entropy(minority_outputs, minority_labels)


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
    print(f"  Learning rate: {config['learning_rate']}")
    print(f"  Dual learning rate: {config['dual_lr']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Training epochs: {config['num_epochs']}")

    print(f"Loaded dual variables:")
    print(f"  μ_minority: {dual_variables['mu_minority']:.6f}")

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

    # Restore dual variables
    model.mu_minority.data = torch.tensor(
        dual_variables["mu_minority"], device=model.mu_minority.device
    )

    print(f"Model loaded successfully!")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Current dual variable: μ = {model.mu_minority.item():.6f}")

    return model, config, dual_variables, history


def hessian_vector_product_pytorch(model, loss_fn, data, labels, v, device):
    """
    PyTorch版本的Hessian向量积计算
    参考TensorFlow版本的hessian_vector_product函数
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

    # 拉格朗日损失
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
    maxiter=50,
    avextol=1e-8,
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
        return (hessian_vector_val - v).detach().cpu().numpy()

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
                avextol=1e-2,  # 更宽松的容差
                maxiter=200,  # 更多迭代次数
            )

            if verbose:
                print("[CG] Solver finished with fallback parameters")

            return torch.tensor(result, device=device, dtype=v.dtype)

        except Exception as e2:
            if verbose:
                print(f"[CG] CG failed even with fallback parameters: {e2}")
            raise e2


def compute_influence_for_test_2488(
    model, train_images, train_labels, test_loader, device, damping=0.02
):
    """
    专门为test_id=2488计算影响函数

    影响函数公式:
    ΔL_test ≈ ∇_θ L_test_classification^T * H_lagrangian^(-1) * ∇_θ L_train_lagrangian * (1-μ)/N

    其中:
    - ∇_θ L_test_classification: 测试点在分类loss上的梯度
    - H_lagrangian: 训练时Lagrangian loss的Hessian矩阵
    - ∇_θ L_train_lagrangian: 训练点在Lagrangian loss上的梯度
    - μ: 对偶变量
    - N: 训练样本总数
    """
    print("=" * 60)
    print("COMPUTING INFLUENCE FOR TEST_ID=2488")
    print("=" * 60)
    print(
        "Formula: ΔL_test ≈ ∇_θ L_test_classification^T * H_lagrangian^(-1) * ∇_θ L_train_lagrangian * (1-μ)/N"
    )
    print("=" * 60)

    # 找到test_id=2488
    test_id = 0
    target_sample = None
    target_label = None

    print(f"Locating test sample ID=2488...")
    for data, labels in test_loader:
        for i in range(len(data)):
            if test_id == 2488:
                target_sample = data[i : i + 1].to(device)
                target_label = labels[i : i + 1].to(device)
                print(f"Found target sample: ID={test_id}, Label={target_label.item()}")
                break
            test_id += 1
        if target_sample is not None:
            break

    if target_sample is None:
        print(f"Error: Test sample ID=2488 not found!")
        return []

    # Step 1: 计算 ∇_θ L_test_classification (测试点在分类loss上的梯度)
    print("\nStep 1: Computing test point classification loss gradient...")
    model.eval()

    test_outputs = model(target_sample)
    test_classification_loss = F.cross_entropy(test_outputs, target_label)

    test_grad = torch.autograd.grad(
        test_classification_loss,
        model.parameters(),
        create_graph=True,
        retain_graph=True,
    )
    test_grad_vector = torch.cat([g.flatten() for g in test_grad])

    print(f"Test classification gradient norm: {torch.norm(test_grad_vector):.2e}")

    # Step 2: 计算 H_lagrangian^(-1) * ∇_θ L_test_classification
    # 其中 H_lagrangian 是训练时Lagrangian loss的Hessian矩阵
    print(
        "\nStep 2: Computing inverse Hessian-vector product using Lagrangian Hessian..."
    )
    inverse_hvp = get_inverse_hvp_cg_pytorch(
        model,
        test_grad_vector,
        train_images,
        train_labels,
        device,
        target_class=TARGET_CLASS,
        tolerance_epsilon=TOLERANCE_EPSILON,
        damping=damping,
        avextol=1e-8,
        cg_seed=42,
        verbose=True,
    )

    print(f"Inverse Lagrangian HVP norm: {torch.norm(inverse_hvp):.2e}")

    # Step 3: 计算每个训练样本的影响
    # 对每个训练样本计算: ∇_θ L_test_classification^T * H_lagrangian^(-1) * ∇_θ L_train_lagrangian * (1-μ)/N
    mu_value = model.mu_minority.item()
    print(f"\nStep 3: Computing influence for {len(train_images)} training samples...")
    print(
        f"Using dual variable μ = {mu_value:.6f}, weight factor (1-μ)/N = {(1-mu_value)/len(train_images):.6e}"
    )
    print(
        "For each training sample: computing ∇_θ L_train_lagrangian and dot product with inverse HVP"
    )
    influence_values = []

    # 使用mini-batch处理训练样本以提高效率
    batch_size = 100
    num_batches = (len(train_images) + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(train_images))

        if batch_idx % 10 == 0:
            print(
                f"  Processing batch {batch_idx+1}/{num_batches} (samples {start_idx}-{end_idx-1})"
            )

        batch_data = train_images[start_idx:end_idx].to(device)
        batch_labels = train_labels[start_idx:end_idx].to(device)

        for i in range(len(batch_data)):
            # 计算单个训练样本在Lagrangian loss上的梯度 ∇_θ L_train_lagrangian
            sample = batch_data[i : i + 1]
            label = batch_labels[i : i + 1]

            outputs = model(sample)
            # 使用Lagrangian loss而不是单纯的classification loss
            lagrangian_loss = lagrangian_loss_fn(
                model, outputs, label, TARGET_CLASS, TOLERANCE_EPSILON
            )

            train_grad = torch.autograd.grad(
                lagrangian_loss,
                model.parameters(),
                create_graph=False,
                retain_graph=False,
            )
            train_grad_vector = torch.cat([g.flatten() for g in train_grad])

            # 计算影响值: ∇_θ L_test_classification^T * H_lagrangian^(-1) * ∇_θ L_train_lagrangian * (1-μ)/N
            mu_value = model.mu_minority.item()
            influence = (
                torch.dot(inverse_hvp, train_grad_vector)
                * (1 - mu_value)
                / len(train_images)
            )
            influence_values.append(influence.item())

    # 分析结果
    influence_array = np.array(influence_values)

    print(f"\nInfluence Analysis Results:")
    print(f"  Total training samples: {len(influence_values)}")
    print(f"  Mean influence: {np.mean(influence_array):.6f}")
    print(f"  Std influence: {np.std(influence_array):.6f}")
    print(f"  Min influence: {np.min(influence_array):.6f}")
    print(f"  Max influence: {np.max(influence_array):.6f}")

    # 找到最有影响的样本（按绝对值排序）
    num_top = 100
    # 按影响值的绝对值排序，找到最有影响力的样本
    most_influential_indices = np.argsort(np.abs(influence_array))[-num_top:][::-1]

    print(f"\nTop {num_top} most influential training samples (by absolute influence):")
    for i, idx in enumerate(most_influential_indices):
        influence_val = influence_array[idx]
        influence_type = "helpful" if influence_val > 0 else "harmful"
        print(
            f"  {i+1:3d}. Sample {idx:4d}: influence = {influence_val:.6f} ({influence_type})"
        )

    return influence_values


def get_top_influential_samples(influence_values, top_k=500):
    """
    根据影响值返回绝对值最大的top-k样本索引及其影响值
    """
    influence_array = np.array(influence_values)
    if influence_array.size == 0:
        raise ValueError("No influence values computed; cannot extract top samples.")

    top_k = min(top_k, influence_array.size)
    most_influential_indices = np.argsort(np.abs(influence_array))[-top_k:][::-1]
    return most_influential_indices, influence_array[most_influential_indices]


def save_top_influential_samples(
    sample_indices, influence_values, top_k, total_count, output_path
):
    """
    将最有影响力样本的索引和影响值保存到文件
    """
    np.savez(
        output_path,
        top_k=top_k,
        total_samples=total_count,
        sample_indices=sample_indices,
        influence_values=influence_values,
    )
    print(f"Saved top-{top_k} influential sample indices to: {output_path}")


def compute_topk_influences_only(
    model,
    train_images,
    train_labels,
    test_loader,
    device,
    top_k=500,
    damping=0.02,
    output_path="top_influential_samples.npz",
):
    """
    仅计算影响函数并保存top-k最重要样本的索引
    """
    influence_values = compute_influence_for_test_2488(
        model, train_images, train_labels, test_loader, device, damping=damping
    )
    sample_indices, influence_subset = get_top_influential_samples(
        influence_values, top_k
    )
    save_top_influential_samples(
        sample_indices,
        influence_subset,
        len(sample_indices),
        len(influence_values),
        output_path,
    )
    print("\nTop influential samples (by absolute influence):")
    for rank, (idx, value) in enumerate(zip(sample_indices, influence_subset), 1):
        influence_type = "helpful" if value > 0 else "harmful"
        print(
            f"  {rank:3d}. Sample {idx:4d}: influence = {value:.6f} ({influence_type})"
        )
    return sample_indices, influence_subset


def load_top_influential_samples(input_path, top_k=None):
    """
    从已保存的npz文件中读取最有影响力的样本索引和影响值
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Precomputed top-k file not found: {input_path}")

    data = np.load(input_path)
    if "sample_indices" not in data or "influence_values" not in data:
        raise KeyError(
            f"{input_path} missing required keys 'sample_indices' or 'influence_values'"
        )

    sample_indices = data["sample_indices"]
    influence_values = data["influence_values"]

    if top_k is not None:
        top_k = min(top_k, len(sample_indices))
        sample_indices = sample_indices[:top_k]
        influence_values = influence_values[:top_k]

    print(
        f"Loaded {len(sample_indices)} precomputed influential samples from {input_path}"
    )
    return sample_indices, influence_values


def remove_topk_and_retrain(
    model,
    train_images,
    train_labels,
    test_loader,
    config,
    device,
    top_k=100,
    num_retrain_epochs=30000,
    topk_output="top_influential_samples.npz",
    use_precomputed=False,
    precomputed_path=None,
):
    """
    移除最有影响力的top-k训练样本并执行retraining验证
    """
    if use_precomputed:
        path_to_load = precomputed_path or topk_output
        print(f"\nLoading precomputed influential samples from {path_to_load} ...")
        sample_indices, influence_values = load_top_influential_samples(
            path_to_load, top_k=top_k
        )
    else:
        print(
            f"\nComputing top-{top_k} influential samples to remove before retraining..."
        )
        sample_indices, influence_values = compute_topk_influences_only(
            model=model,
            train_images=train_images,
            train_labels=train_labels,
            test_loader=test_loader,
            device=device,
            top_k=top_k,
            output_path=topk_output,
        )
    sample_indices_list = [int(idx) for idx in sample_indices]
    print(f"\nStarting retraining after removing {len(sample_indices_list)} samples...")
    retrain_result = retraining_validation(
        model=model,
        test_id=2488,
        train_indices_to_remove=sample_indices_list,
        train_images=train_images,
        train_labels=train_labels,
        test_loader=test_loader,
        config=config,
        num_retrain_epochs=num_retrain_epochs,
        device=device,
    )
    summary = {
        "removed_indices": sample_indices_list,
        "removed_influences": influence_values.tolist(),
        "retraining_result": retrain_result,
    }
    return summary


def retraining_validation(
    model,
    test_id,
    train_indices_to_remove,
    train_images,
    train_labels,
    test_loader,
    config,
    num_retrain_epochs=30000,
    device="cuda",
):
    """
    Validate the predicted change by retraining after removal.

    Args:
        model: 训练好的模型
        test_id: 测试样本ID
        train_indices_to_remove: 要移除的训练样本索引列表
        train_images: 训练图像
        train_labels: 训练标签
        test_loader: 测试数据加载器
        config: 模型配置
        num_retrain_epochs: retraining轮数
        device: 设备

    Returns:
        actual_loss_change: 实际的loss变化
    """
    print(f"\n{'='*60}")
    print(f"RETRAINING VALIDATION")
    print(f"{'='*60}")
    print(f"Test ID: {test_id}")
    print(f"Number of training samples to remove: {len(train_indices_to_remove)}")
    print(f"Retraining epochs: {num_retrain_epochs}")

    # 获取原始模型在测试样本上的loss
    model.eval()
    with torch.no_grad():
        test_sample = test_loader.dataset.tensors[0][test_id : test_id + 1].to(device)
        test_label = test_loader.dataset.tensors[1][test_id : test_id + 1].to(device)
        original_output = model(test_sample)
        original_classification_loss = F.cross_entropy(
            original_output, test_label
        ).item()

        # 计算Lagrangian loss
        original_minority_loss = compute_minority_class_loss(
            original_output, test_label, config["target_class"]
        ).item()
        original_constraint = (
            original_minority_loss
            - original_classification_loss
            - config["tolerance_epsilon"]
        )
        original_lagrangian_loss = (
            original_classification_loss
            + model.mu_minority.item() * original_constraint
        )

    print(f"Original test loss (classification): {original_classification_loss:.6f}")
    print(f"Original test loss (Lagrangian): {original_lagrangian_loss:.6f}")

    # 创建移除指定样本后的训练数据
    all_train_indices = set(range(len(train_images)))
    remaining_indices = list(all_train_indices - set(train_indices_to_remove))

    print(f"Original training samples: {len(train_images)}")
    print(f"Remaining training samples: {len(remaining_indices)}")
    print(f"Removed samples: {len(train_indices_to_remove)}")

    # 创建新的训练数据
    remaining_train_images = train_images[remaining_indices]
    remaining_train_labels = train_labels[remaining_indices]

    # 创建模型副本进行retraining
    retrained_model = FairCNN(
        input_channels=1,
        num_classes=10,
        hidden1_units=8,
        hidden2_units=8,
        hidden3_units=8,
        weight_decay=0.001,
        dual_lr=config["dual_lr"],
        tolerance_epsilon=config["tolerance_epsilon"],
    ).to(device)

    # 复制原始模型参数
    retrained_model.load_state_dict(model.state_dict())
    retrained_model.mu_minority.data = model.mu_minority.data.clone()

    # 固定dual variables (类似sanity check)
    retrained_model.mu_minority.requires_grad_(False)
    print(f"Fixed dual variable: μ = {retrained_model.mu_minority.item():.6f}")

    # 使用SGD优化器 (类似sanity check)
    initial_lr = 0.0001
    optimizer = torch.optim.SGD(
        retrained_model.parameters(), lr=initial_lr, momentum=0.9, weight_decay=0.001
    )

    # Learning rate decay scheduler (类似sanity check)
    def get_lr_multiplier(epoch):
        if epoch < 10000:
            return 1.0
        elif epoch < 20000:
            return 0.1
        else:
            return 0.01

    print(f"\nStarting retraining...")
    retrained_model.train()

    data = remaining_train_images.to(device)
    labels = remaining_train_labels.to(device)
    for epoch in range(num_retrain_epochs):
        # Apply learning rate decay
        lr_multiplier = get_lr_multiplier(epoch)
        for param_group in optimizer.param_groups:
            param_group["lr"] = initial_lr * lr_multiplier

        # Forward pass
        outputs = retrained_model(data)
        classification_loss = F.cross_entropy(outputs, labels)
        minority_loss = compute_minority_class_loss(
            outputs, labels, config["target_class"]
        )

        # Compute constraint
        constraint = minority_loss - classification_loss - config["tolerance_epsilon"]

        # Compute Lagrangian loss (dual variable is fixed)
        lagrangian_loss = classification_loss + retrained_model.mu_minority * constraint

        # Backward pass
        optimizer.zero_grad()
        lagrangian_loss.backward()
        optimizer.step()

        if epoch % 5000 == 0:
            print(f"  Epoch {epoch:5d}: Loss = {lagrangian_loss.item():.6f}")

    # 计算retrained模型在测试样本上的loss
    retrained_model.eval()
    with torch.no_grad():
        retrained_output = retrained_model(test_sample)
        retrained_classification_loss = F.cross_entropy(
            retrained_output, test_label
        ).item()

        # 计算Lagrangian loss
        retrained_minority_loss = compute_minority_class_loss(
            retrained_output, test_label, config["target_class"]
        ).item()
        retrained_constraint = (
            retrained_minority_loss
            - retrained_classification_loss
            - config["tolerance_epsilon"]
        )
        retrained_lagrangian_loss = (
            retrained_classification_loss
            + retrained_model.mu_minority.item() * retrained_constraint
        )

    # 计算实际的loss变化
    actual_classification_change = (
        retrained_classification_loss - original_classification_loss
    )
    actual_lagrangian_change = retrained_lagrangian_loss - original_lagrangian_loss

    print(f"\nRetraining Results:")
    print(f"  Original test loss (classification):  {original_classification_loss:.6f}")
    print(
        f"  Retrained test loss (classification): {retrained_classification_loss:.6f}"
    )
    print(f"  Classification loss change:  {actual_classification_change:.6f}")
    print(f"  Original test loss (Lagrangian):  {original_lagrangian_loss:.6f}")
    print(f"  Retrained test loss (Lagrangian): {retrained_lagrangian_loss:.6f}")
    print(f"  Lagrangian loss change:  {actual_lagrangian_change:.6f}")

    return {
        "classification_change": actual_classification_change,
        "lagrangian_change": actual_lagrangian_change,
        "original_classification": original_classification_loss,
        "retrained_classification": retrained_classification_loss,
        "original_lagrangian": original_lagrangian_loss,
        "retrained_lagrangian": retrained_lagrangian_loss,
    }


def compare_influence_with_retraining(
    model,
    test_id,
    train_images,
    train_labels,
    test_loader,
    config,
    damping=0.02,
    top_k=20,
    num_retrain_epochs=30000,
    device="cuda",
):
    """
    比较influence function预测与实际retraining结果
    """
    print(f"\n{'='*60}")
    print(f"INFLUENCE vs RETRAINING COMPARISON")
    print(f"{'='*60}")

    # 计算influence values
    print("Step 1: Computing influence values...")
    influence_values = compute_influence_for_test_2488(
        model, train_images, train_labels, test_loader, device, damping=damping
    )
    influence_array = np.array(influence_values)

    # 选择top-k最有影响力的样本进行retraining验证
    most_influential_indices = np.argsort(np.abs(influence_array))[-top_k:][::-1]
    predicted_influences = influence_array[most_influential_indices]

    print(
        f"\nStep 2: Retraining validation for top-{top_k} most influential samples..."
    )

    actual_classification_changes = []
    actual_lagrangian_changes = []
    predicted_changes = []
    detailed_results = []

    for i, train_idx in enumerate(most_influential_indices):
        print(f"\n--- Sample {i+1}/{top_k}: Training sample {train_idx} ---")
        print(f"Predicted influence: {predicted_influences[i]:.6f}")

        # 实际retraining
        retraining_result = retraining_validation(
            model,
            test_id,
            [train_idx],
            train_images,
            train_labels,
            test_loader,
            config,
            num_retrain_epochs,
            device=device,
        )

        actual_classification_change = retraining_result["classification_change"]
        actual_lagrangian_change = retraining_result["lagrangian_change"]

        actual_classification_changes.append(actual_classification_change)
        actual_lagrangian_changes.append(actual_lagrangian_change)
        predicted_changes.append(predicted_influences[i])

        # 保存详细结果
        detailed_results.append(
            {
                "train_idx": train_idx,
                "predicted_influence": predicted_influences[i],
                "actual_classification_change": actual_classification_change,
                "actual_lagrangian_change": actual_lagrangian_change,
                "original_classification": retraining_result["original_classification"],
                "retrained_classification": retraining_result[
                    "retrained_classification"
                ],
                "original_lagrangian": retraining_result["original_lagrangian"],
                "retrained_lagrangian": retraining_result["retrained_lagrangian"],
            }
        )

        print(
            f"Predicted vs Actual (Classification): {predicted_influences[i]:.6f} vs {actual_classification_change:.6f}"
        )
        print(
            f"Predicted vs Actual (Lagrangian): {predicted_influences[i]:.6f} vs {actual_lagrangian_change:.6f}"
        )
        print(
            f"Classification Difference: {abs(predicted_influences[i] - actual_classification_change):.6f}"
        )
        print(
            f"Lagrangian Difference: {abs(predicted_influences[i] - actual_lagrangian_change):.6f}"
        )

    # 计算相关性
    classification_correlation = np.corrcoef(
        predicted_changes, actual_classification_changes
    )[0, 1]
    lagrangian_correlation = np.corrcoef(predicted_changes, actual_lagrangian_changes)[
        0, 1
    ]

    # 计算平均绝对误差
    classification_mae = np.mean(
        np.abs(np.array(predicted_changes) - np.array(actual_classification_changes))
    )
    lagrangian_mae = np.mean(
        np.abs(np.array(predicted_changes) - np.array(actual_lagrangian_changes))
    )

    print(f"\n{'='*60}")
    print(f"COMPARISON RESULTS")
    print(f"{'='*60}")
    print(f"Number of samples compared: {top_k}")
    print(f"Classification Loss Correlation: {classification_correlation:.4f}")
    print(f"Lagrangian Loss Correlation: {lagrangian_correlation:.4f}")
    print(f"Classification MAE: {classification_mae:.6f}")
    print(f"Lagrangian MAE: {lagrangian_mae:.6f}")

    # 显示详细比较
    print(f"\nDetailed comparison (Classification Loss):")
    print(f"{'Sample':<8} {'Predicted':<12} {'Actual':<12} {'Difference':<12}")
    print(f"{'-'*50}")
    for i in range(top_k):
        diff = abs(predicted_changes[i] - actual_classification_changes[i])
        print(
            f"{most_influential_indices[i]:<8} {predicted_changes[i]:<12.6f} {actual_classification_changes[i]:<12.6f} {diff:<12.6f}"
        )

    print(f"\nDetailed comparison (Lagrangian Loss):")
    print(f"{'Sample':<8} {'Predicted':<12} {'Actual':<12} {'Difference':<12}")
    print(f"{'-'*50}")
    for i in range(top_k):
        diff = abs(predicted_changes[i] - actual_lagrangian_changes[i])
        print(
            f"{most_influential_indices[i]:<8} {predicted_changes[i]:<12.6f} {actual_lagrangian_changes[i]:<12.6f} {diff:<12.6f}"
        )

    # 保存结果到文件
    results_data = {
        "test_id": test_id,
        "top_k": top_k,
        "num_retrain_epochs": num_retrain_epochs,
        "predicted_influences": predicted_changes,
        "actual_classification_changes": actual_classification_changes,
        "actual_lagrangian_changes": actual_lagrangian_changes,
        "classification_correlation": classification_correlation,
        "lagrangian_correlation": lagrangian_correlation,
        "classification_mae": classification_mae,
        "lagrangian_mae": lagrangian_mae,
        "sample_indices": most_influential_indices,
        "detailed_results": detailed_results,
    }

    # 保存到numpy文件
    np.savez("influence_retraining_comparison.npz", **results_data)
    print(f"\nResults saved to: influence_retraining_comparison.npz")

    return results_data


def parse_args():
    parser = argparse.ArgumentParser(description="Influence analysis utilities")
    parser.add_argument(
        "--mode",
        choices=["topk", "comparison", "retrain_topk"],
        default="topk",
        help="topk: 仅计算并保存最重要样本；comparison: 进行retraining对比；retrain_topk: 移除top-k后retraining",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=500,
        dest="top_k",
        help="需要保存的最重要样本数量（topk模式）",
    )
    parser.add_argument(
        "--topk-output",
        type=str,
        default="top_influential_samples.npz",
        help="topk模式下保存样本索引与影响值的输出文件",
    )
    parser.add_argument(
        "--topk-input",
        type=str,
        default="",
        help="retrain_topk模式下使用的预计算top-k结果文件路径（可选）",
    )
    parser.add_argument(
        "--comparison-top-k",
        type=int,
        default=100,
        help="comparison模式下参与retraining验证的样本数量",
    )
    parser.add_argument(
        "--comparison-epochs",
        type=int,
        default=30000,
        help="comparison模式下retraining的迭代次数",
    )
    parser.add_argument(
        "--remove-top-k",
        type=int,
        default=100,
        help="retrain_topk模式下需要移除并重新训练的样本数量",
    )
    parser.add_argument(
        "--retrain-epochs",
        type=int,
        default=30000,
        help="retrain_topk模式下retraining的迭代次数",
    )
    parser.add_argument(
        "--use-precomputed-topk",
        action="store_true",
        help="在retrain_topk模式下使用已保存的top-k文件而不是重新计算",
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/simple_fair_model_checkpoint.pth"
    )
    parser.add_argument(
        "--limit", type=int, help="Use the first N training samples for a quick run"
    )
    parser.add_argument(
        "--damping",
        type=float,
        default=0.02,
        help="Hessian damping for topk and comparison",
    )
    return parser.parse_args()


def main():
    """Main function."""
    args = parse_args()
    print("=" * 60)
    print("Influence Analysis for Test_ID=2488")
    print("=" * 60)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    train_images, train_labels, val_images, val_labels, test_images, test_labels = (
        load_mnist_data()
    )

    if args.limit is not None:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        train_images = train_images[: args.limit]
        train_labels = train_labels[: args.limit]

    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        train_images, train_labels, val_images, val_labels, test_images, test_labels
    )

    # Load model from checkpoint
    checkpoint_path = args.checkpoint
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint file not found: {checkpoint_path}")
        raise SystemExit("Run train.py first or pass --checkpoint.")

    model, config, dual_variables, history = load_model_from_checkpoint(checkpoint_path)
    model = model.to(device)

    if args.mode == "topk":
        print(
            f"\nComputing and saving top-{args.top_k} influential samples (no retraining)..."
        )
        compute_topk_influences_only(
            model=model,
            train_images=train_images,
            train_labels=train_labels,
            test_loader=test_loader,
            device=device,
            damping=args.damping,
            top_k=args.top_k,
            output_path=args.topk_output,
        )
        print(f"\nSummary:")
        print(f"  Model loaded successfully from checkpoint")
        print(f"  Dual variable restored: μ = {model.mu_minority.item():.6f}")
        print(
            f"  Saved top-{args.top_k} influential sample indices to {args.topk_output}"
        )
    elif args.mode == "comparison":
        # Directly compare with retraining validation
        # (This will compute influence values internally)
        print(f"\nStarting retraining validation comparison...")
        comparison_results = compare_influence_with_retraining(
            model=model,
            test_id=2488,
            train_images=train_images,
            train_labels=train_labels,
            test_loader=test_loader,
            config=config,
            damping=args.damping,
            top_k=args.comparison_top_k,
            num_retrain_epochs=args.comparison_epochs,
            device=device,
        )

        print(f"\nSummary:")
        print(f"  Model loaded successfully from checkpoint")
        print(f"  Dual variable restored: μ = {model.mu_minority.item():.6f}")
        print(
            f"  Target test sample: ID=2488, Label={test_loader.dataset.tensors[1][2488].item()}"
        )
        print(
            f"  Classification Loss Correlation: {comparison_results['classification_correlation']:.4f}"
        )
        print(
            f"  Lagrangian Loss Correlation: {comparison_results['lagrangian_correlation']:.4f}"
        )
        print(f"  Classification MAE: {comparison_results['classification_mae']:.6f}")
        print(f"  Lagrangian MAE: {comparison_results['lagrangian_mae']:.6f}")
        print(f"  Results saved to: influence_retraining_comparison.npz")
    else:
        print(
            f"\nRemoving top-{args.remove_top_k} influential samples and retraining..."
        )
        retrain_summary = remove_topk_and_retrain(
            model=model,
            train_images=train_images,
            train_labels=train_labels,
            test_loader=test_loader,
            config=config,
            device=device,
            top_k=args.remove_top_k,
            num_retrain_epochs=args.retrain_epochs,
            topk_output=args.topk_output,
            use_precomputed=args.use_precomputed_topk,
            precomputed_path=args.topk_input or None,
        )
        result = retrain_summary["retraining_result"]
        print(f"\nSummary:")
        print(f"  Model loaded successfully from checkpoint")
        print(f"  Dual variable restored: μ = {model.mu_minority.item():.6f}")
        print(f"  Removed samples: {len(retrain_summary['removed_indices'])}")
        print(f"  Classification loss change: {result['classification_change']:.6f}")
        print(f"  Lagrangian loss change: {result['lagrangian_change']:.6f}")


if __name__ == "__main__":
    main()
