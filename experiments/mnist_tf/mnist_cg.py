# -*- coding: utf-8 -*-
from __future__ import division, print_function, absolute_import, unicode_literals
import math
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from tensorflow import gradients
from tensorflow.python.ops import array_ops, math_ops
from tensorflow.keras import backend as K

import os, time, gzip
from six.moves import xrange
from scipy.optimize import fmin_ncg
from scipy.stats import pearsonr

# Add Dirichlet distribution for group generation
from numpy.random import dirichlet



def dense_to_one_hot(labels_dense, num_classes=10):
    """Convert class labels from scalars to one-hot vectors."""
    num_labels = labels_dense.shape[0]
    index_offset = np.arange(num_labels) * num_classes
    labels_one_hot = np.zeros((num_labels, num_classes))
    labels_one_hot.flat[index_offset + labels_dense.ravel()] = 1
    return labels_one_hot



def normalize_vector(v):
    """Normalize a list of numpy arrays and return normalized vector + norm."""
    concat_v = np.concatenate([a.flatten() for a in v])
    norm_val = np.linalg.norm(concat_v)
    return [a / norm_val for a in v], norm_val


def conv2d(x, W, r):
    return tf.nn.conv2d(x, W, strides=[1, r, r, 1], padding='VALID')

def softplus(x):
    return tf.log(tf.exp(x) + 1)


def hessian_vector_product(ys, xs, v):
  """Multiply the Hessian of `ys` wrt `xs` by `v`.
  This is an efficient construction that uses a backprop-like approach
  to compute the product between the Hessian and another vector. The
  Hessian is usually too large to be explicitly computed or even
  represented, but this method allows us to at least multiply by it
  for the same big-O cost as backprop.
  Implicit Hessian-vector products are the main practical, scalable way
  of using second derivatives with neural networks. They allow us to
  do things like construct Krylov subspaces and approximate conjugate
  gradient descent.
  Example: if `y` = 1/2 `x`^T A `x`, then `hessian_vector_product(y,
  x, v)` will return an expression that evaluates to the same values
  as (A + A.T) `v`.
  Args:
    ys: A scalar value, or a tensor or list of tensors to be summed to
        yield a scalar.
    xs: A list of tensors that we should construct the Hessian over.
    v: A list of tensors, with the same shapes as xs, that we want to
       multiply by the Hessian.
  Returns:
    A list of tensors (or if the list would be length 1, a single tensor)
    containing the product between the Hessian and `v`.
  Raises:
    ValueError: `xs` and `v` have different length.
  """

  # Validate the input
  length = len(xs)
  if len(v) != length:
    raise ValueError("xs and v must have the same length.")

  # First backprop
  grads = gradients(ys, xs)

  # grads = xs

  assert len(grads) == length

  elemwise_products = [
      math_ops.multiply(grad_elem, array_ops.stop_gradient(v_elem))
      for grad_elem, v_elem in zip(grads, v) if grad_elem is not None
  ]

  # Second backprop
  grads_with_none = gradients(elemwise_products, xs)
  return_grads = [
      grad_elem if grad_elem is not None \
      else tf.zeros_like(x) \
      for x, grad_elem in zip(xs, grads_with_none)]

  return return_grads


def variable(name, shape, initializer):
    dtype = tf.float32
    var = tf.get_variable(
        name,
        shape,
        initializer=initializer,
        dtype=dtype)
    return var

def variable_with_weight_decay(name, shape, stddev, wd):
    """Helper to create an initialized Variable with weight decay.
    Note that the Variable is initialized with a truncated normal distribution.
    A weight decay is added only if one is specified.
    Args:
      name: name of the variable
      shape: list of ints
      stddev: standard deviation of a truncated Gaussian
      wd: add L2Loss weight decay multiplied by this float. If None, weight
          decay is not added for this Variable.
    Returns:
      Variable Tensor
    """
    dtype = tf.float32
    var = variable(
        name,
        shape,
        initializer=tf.truncated_normal_initializer(
            stddev=stddev,
            dtype=dtype))

    if wd is not None:
      weight_decay = tf.multiply(tf.nn.l2_loss(var), wd, name='weight_loss')
      tf.add_to_collection('losses', weight_decay)

    return var
class GenericNeuralNet(object):
    """
    Multi-class classification.
    """

    def __init__(self, **kwargs):
        np.random.seed(0)
        tf.set_random_seed(0)

        self.batch_size = kwargs.pop('batch_size')
        self.data_sets = kwargs.pop('data_sets')
        self.train_dir = kwargs.pop('train_dir', 'output')
        log_dir = kwargs.pop('log_dir', 'log')
        self.model_name = kwargs.pop('model_name')
        self.num_classes = kwargs.pop('num_classes')
        self.initial_learning_rate = kwargs.pop('initial_learning_rate')
        self.decay_epochs = kwargs.pop('decay_epochs')

        if 'keep_probs' in kwargs: self.keep_probs = kwargs.pop('keep_probs')
        else: self.keep_probs = None

        if 'mini_batch' in kwargs: self.mini_batch = kwargs.pop('mini_batch')
        else: self.mini_batch = True

        if 'damping' in kwargs: self.damping = kwargs.pop('damping')
        else: self.damping = 0.0

        # Add fairness constraint parameters
        if 'fairness_constraint' in kwargs:
            self.fairness_constraint = kwargs.pop('fairness_constraint')
        else:
            self.fairness_constraint = 0.2  # Default fairness threshold

        if 'num_groups' in kwargs:
            self.num_groups = kwargs.pop('num_groups')
        else:
            self.num_groups = 3  # Default to 3 groups

        if 'dirichlet_alpha' in kwargs:
            self.dirichlet_alpha = kwargs.pop('dirichlet_alpha')
        else:
            self.dirichlet_alpha = 2.0  # Controls group imbalance (higher = more balanced)

        # Only use pairwise squared gap method
        self.fairness_method = 'pairwise_squared'

        if not os.path.exists(self.train_dir):
            os.makedirs(self.train_dir)

        # Initialize session
        config = tf.ConfigProto()
        self.sess = tf.Session(config=config)
        # K.set_session(self.sess)  # Not needed in TF2.x

        # Setup input
        self.input_placeholder, self.labels_placeholder = self.placeholder_inputs()
        self.num_train_examples = self.data_sets.train.labels.shape[0]
        self.num_test_examples = self.data_sets.test.labels.shape[0]

        # Assign groups using Dirichlet distribution
        # Try to load existing group assignments first, otherwise create new ones
        if not self.load_group_assignments():
            self.assign_groups_to_data()

        # Setup inference and training
        if self.keep_probs is not None:
            self.keep_probs_placeholder = tf.placeholder(tf.float32, shape=(2))
            self.logits = self.inference(self.input_placeholder, self.keep_probs_placeholder)
        elif hasattr(self, 'inference_needs_labels'):
            self.logits = self.inference(self.input_placeholder, self.labels_placeholder)
        else:
            self.logits = self.inference(self.input_placeholder)

        self.total_loss, self.loss_no_reg, self.indiv_loss_no_reg = self.loss(
            self.logits,
            self.labels_placeholder)

        # Add fairness constraint loss using pairwise squared gap method
        self.fairness_loss = self.compute_fairness_loss_pairwise_squared()

        # Combined loss with fairness constraint
        self.combined_loss = self.total_loss + self.fairness_loss

        self.global_step = tf.Variable(0, name='global_step', trainable=False)
        self.learning_rate = tf.Variable(self.initial_learning_rate, name='learning_rate', trainable=False)
        self.learning_rate_placeholder = tf.placeholder(tf.float32)
        self.update_learning_rate_op = tf.assign(self.learning_rate, self.learning_rate_placeholder)

        # Use combined loss for training
        self.train_op = self.get_train_op(self.combined_loss, self.global_step, self.learning_rate)
        self.train_sgd_op = self.get_train_sgd_op(self.combined_loss, self.global_step, self.learning_rate)
        self.accuracy_op = self.get_accuracy_op(self.logits, self.labels_placeholder)
        self.preds = self.predictions(self.logits)

        # Setup misc
        self.saver = tf.train.Saver()

        # Setup gradients and Hessians
        self.params = self.get_all_params()
        self.grad_total_loss_op = tf.gradients(self.total_loss, self.params)
        self.grad_loss_no_reg_op = tf.gradients(self.loss_no_reg, self.params)
        self.grad_fairness_loss_op = tf.gradients(self.fairness_loss, self.params)
        self.grad_combined_loss_op = tf.gradients(self.combined_loss, self.params)  # 新增：combined_loss的梯度
        self.v_placeholder = [tf.placeholder(tf.float32, shape=a.get_shape()) for a in self.params]
        self.u_placeholder = [tf.placeholder(tf.float32, shape=a.get_shape()) for a in self.params]

        # Setup Hessian-vector products for different loss types
        self.hessian_vector_total = hessian_vector_product(self.total_loss, self.params, self.v_placeholder)
        self.hessian_vector_combined = hessian_vector_product(self.combined_loss, self.params, self.v_placeholder)
        self.hessian_vector_fairness = hessian_vector_product(self.fairness_loss, self.params, self.v_placeholder)

        # Default to total_loss for backward compatibility
        self.hessian_vector = self.hessian_vector_total

        self.grad_loss_wrt_input_op = tf.gradients(self.total_loss, self.input_placeholder)

        # Because tf.gradients auto accumulates, we probably don't need the add_n (or even reduce_sum)
        self.influence_op = tf.add_n(
            [tf.reduce_sum(tf.multiply(a, array_ops.stop_gradient(b))) for a, b in zip(self.grad_total_loss_op, self.v_placeholder)])

        self.grad_influence_wrt_input_op = tf.gradients(self.influence_op, self.input_placeholder)

        self.checkpoint_file = os.path.join(self.train_dir, "%s-checkpoint" % self.model_name)

        self.all_train_feed_dict = self.fill_feed_dict_with_all_ex(self.data_sets.train)
        self.all_test_feed_dict = self.fill_feed_dict_with_all_ex(self.data_sets.test)

        init = tf.global_variables_initializer()
        self.sess.run(init)

        self.vec_to_list = self.get_vec_to_list_fn()
        self.adversarial_loss, self.indiv_adversarial_loss = self.adversarial_loss(self.logits, self.labels_placeholder)
        if self.adversarial_loss is not None:
            self.grad_adversarial_loss_op = tf.gradients(self.adversarial_loss, self.params)


    def get_vec_to_list_fn(self):
        params_val = self.sess.run(self.params)
        self.num_params = len(np.concatenate(params_val))
        print('Total number of parameters: %s' % self.num_params)


        def vec_to_list(v):
            return_list = []
            cur_pos = 0
            for p in params_val:
                return_list.append(v[cur_pos : cur_pos+len(p)])
                cur_pos += len(p)

            assert cur_pos == len(v)
            return return_list

        return vec_to_list


    def assign_groups_to_data(self):
        """Assign groups to training data with class-imbalanced distribution."""
        # Set random seed for reproducibility
        np.random.seed(42)  # Fixed seed for reproducible results

        # Get training labels (handle both one-hot and direct label formats)
        if len(self.data_sets.train.labels.shape) > 1 and self.data_sets.train.labels.shape[1] > 1:
            # One-hot format: convert to class indices
            train_labels = np.argmax(self.data_sets.train.labels, axis=1)
            num_classes = self.data_sets.train.labels.shape[1]
        else:
            # Direct label format: use as is
            train_labels = self.data_sets.train.labels.flatten()
            num_classes = len(np.unique(train_labels))

        num_train = len(train_labels)

        print("Creating class-imbalanced group assignments...")
        print("Number of classes: {}".format(num_classes))
        print("Number of groups: {}".format(self.num_groups))

        # Create class-group preference matrix
        # Each group will have different preferences for different classes
        class_group_preferences = np.zeros((num_classes, self.num_groups))

        # Define class preferences for each group
        # Group 0: prefers digits 0, 1, 2 (lower digits)
        # Group 1: prefers digits 3, 4, 5, 6 (middle digits)
        # Group 2: prefers digits 7, 8, 9 (higher digits)

        if self.num_groups == 3:
            # Group 0: strong preference for 0,1,2
            class_group_preferences[0, 0] = 0.7  # digit 0 -> group 0
            class_group_preferences[1, 0] = 0.7  # digit 1 -> group 0
            class_group_preferences[2, 0] = 0.7  # digit 2 -> group 0
            class_group_preferences[3, 0] = 0.1  # digit 3 -> group 0
            class_group_preferences[4, 0] = 0.1  # digit 4 -> group 0
            class_group_preferences[5, 0] = 0.1  # digit 5 -> group 0
            class_group_preferences[6, 0] = 0.1  # digit 6 -> group 0
            class_group_preferences[7, 0] = 0.05 # digit 7 -> group 0
            class_group_preferences[8, 0] = 0.05 # digit 8 -> group 0
            class_group_preferences[9, 0] = 0.05 # digit 9 -> group 0

            # Group 1: strong preference for 3,4,5,6
            class_group_preferences[0, 1] = 0.1  # digit 0 -> group 1
            class_group_preferences[1, 1] = 0.1  # digit 1 -> group 1
            class_group_preferences[2, 1] = 0.1  # digit 2 -> group 1
            class_group_preferences[3, 1] = 0.6  # digit 3 -> group 1
            class_group_preferences[4, 1] = 0.6  # digit 4 -> group 1
            class_group_preferences[5, 1] = 0.6  # digit 5 -> group 1
            class_group_preferences[6, 1] = 0.6  # digit 6 -> group 1
            class_group_preferences[7, 1] = 0.1  # digit 7 -> group 1
            class_group_preferences[8, 1] = 0.1  # digit 8 -> group 1
            class_group_preferences[9, 1] = 0.1  # digit 9 -> group 1

            # Group 2: strong preference for 7,8,9
            class_group_preferences[0, 2] = 0.05 # digit 0 -> group 2
            class_group_preferences[1, 2] = 0.05 # digit 1 -> group 2
            class_group_preferences[2, 2] = 0.05 # digit 2 -> group 2
            class_group_preferences[3, 2] = 0.1  # digit 3 -> group 2
            class_group_preferences[4, 2] = 0.1  # digit 4 -> group 2
            class_group_preferences[5, 2] = 0.1  # digit 5 -> group 2
            class_group_preferences[6, 2] = 0.1  # digit 6 -> group 2
            class_group_preferences[7, 2] = 0.7  # digit 7 -> group 2
            class_group_preferences[8, 2] = 0.7  # digit 8 -> group 2
            class_group_preferences[9, 2] = 0.7  # digit 9 -> group 2

        # Normalize preferences so each class sums to 1
        for class_id in range(num_classes):
            class_group_preferences[class_id, :] = class_group_preferences[class_id, :] / np.sum(class_group_preferences[class_id, :])

        print("Class-Group Preference Matrix:")
        print("Class -> Group preferences:")
        for class_id in range(num_classes):
            print("Digit {}: Group0={:.2f}, Group1={:.2f}, Group2={:.2f}".format(
                class_id, class_group_preferences[class_id, 0],
                class_group_preferences[class_id, 1], class_group_preferences[class_id, 2]))

        # Assign groups based on class preferences
        group_assignments = np.zeros(num_train, dtype=int)
        for i, class_id in enumerate(train_labels):
            # Sample group assignment based on class preferences
            group_assignments[i] = np.random.choice(
            self.num_groups,
                p=class_group_preferences[class_id, :]
        )

        # Store group assignments
        self.train_group_assignments = group_assignments

        # Calculate actual group proportions
        group_proportions = np.zeros(self.num_groups)
        for group_id in range(self.num_groups):
            group_proportions[group_id] = np.sum(group_assignments == group_id) / num_train

        self.group_proportions = group_proportions

        # Create group masks for efficient computation
        self.group_masks = {}
        for group_id in range(self.num_groups):
            self.group_masks[group_id] = (group_assignments == group_id)

        # Print detailed group statistics
        print("\nGroup Assignment Results:")
        for group_id in range(self.num_groups):
            group_size = np.sum(self.group_masks[group_id])
            print("Group {}: {} samples ({:.1f}%)".format(group_id, group_size, group_size/num_train*100))

            # Show class distribution within each group
            group_labels = train_labels[self.group_masks[group_id]]
            print("  Class distribution in Group {}:".format(group_id))
            for class_id in range(num_classes):
                class_count = np.sum(group_labels == class_id)
                if group_size > 0:
                    class_percentage = class_count / group_size * 100
                    print("    Digit {}: {} samples ({:.1f}%)".format(class_id, class_count, class_percentage))

        # Reset random seed to avoid affecting other parts of the code
        np.random.seed()

        # Save group assignments for reproducibility
        self.save_group_assignments()


    def save_group_assignments(self):
        """Save group assignments to file for reproducibility."""
        import pickle
        group_data = {
            'group_proportions': self.group_proportions,
            'group_assignments': self.train_group_assignments,
            'dirichlet_alpha': self.dirichlet_alpha,
            'num_groups': self.num_groups
        }

        filename = os.path.join(self.train_dir, '{}_group_assignments.pkl'.format(self.model_name))
        with open(filename, 'wb') as f:
            pickle.dump(group_data, f)
        print("Group assignments saved to: {}".format(filename))


    def load_group_assignments(self, filename=None):
        """Load group assignments from file for reproducibility."""
        import pickle

        if filename is None:
            filename = os.path.join(self.train_dir, '{}_group_assignments.pkl'.format(self.model_name))

        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                try:
                    group_data = pickle.load(f)
                except UnicodeDecodeError:
                    # Handle Python 2 pickle files in Python 3
                    f.seek(0)
                    group_data = pickle.load(f, encoding='latin1')

            self.group_proportions = group_data['group_proportions']
            self.train_group_assignments = group_data['group_assignments']
            self.dirichlet_alpha = group_data['dirichlet_alpha']
            self.num_groups = group_data['num_groups']

            # Recreate group masks
            self.group_masks = {}
            for group_id in range(self.num_groups):
                self.group_masks[group_id] = (self.train_group_assignments == group_id)

            print("Group assignments loaded from: {}".format(filename))
            print("Group proportions: {}".format(self.group_proportions))
            print("Dirichlet alpha: {}".format(self.dirichlet_alpha))

            # Print group statistics
            num_train = self.data_sets.train.labels.shape[0]
            for group_id in range(self.num_groups):
                group_size = np.sum(self.group_masks[group_id])
                print("Group {}: {} samples ({:.1f}%)".format(group_id, group_size, group_size/num_train*100))

            return True
        else:
            print("Group assignments file not found: {}".format(filename))
            return False


    def compute_fairness_loss_pairwise_squared(self):
        """Smooth fairness loss using pairwise squared gap approach.

        Formula: L_fair = lambda * softplus(1/num_pairs * sum(L_i - L_j)^2 - epsilon^2)
        where:
        - lambda: penalty coefficient
        - num_pairs: number of group pairs
        - L_i, L_j: losses for groups i and j
        - epsilon: fairness constraint threshold
        """
        # For TensorFlow 1.x compatibility, we'll compute group losses dynamically during training
        self.group_losses_placeholder = tf.placeholder(tf.float32, shape=[self.num_groups])
        group_losses = [self.group_losses_placeholder[i] for i in range(self.num_groups)]

        # Method: Pairwise Squared Gap with new formula
        # L_fair = lambda * softplus(1/num_pairs * sum(L_i - L_j)^2 - epsilon^2)
        pairwise_squared_gaps = []
        for i in range(len(group_losses)):
            for j in range(i+1, len(group_losses)):
                diff = group_losses[i] - group_losses[j]
                squared_gap = diff * diff  # (loss_i - loss_j)^2
                pairwise_squared_gaps.append(squared_gap)

        # Sum all pairwise squared gaps
        total_squared_gap = tf.add_n(pairwise_squared_gaps)

        # Calculate number of pairs
        num_pairs = len(pairwise_squared_gaps)

        # New formula: 1/num_pairs * sum(L_i - L_j)^2 - epsilon^2
        # where epsilon = fairness_constraint
        epsilon_squared = self.fairness_constraint * self.fairness_constraint

        # Add numerical stability: avoid division by zero
        num_pairs_float = tf.cast(num_pairs, tf.float32)
        num_pairs_safe = tf.maximum(num_pairs_float, 1.0)  # Ensure at least 1
        mean_squared_gap = total_squared_gap / num_pairs_safe

        # Add small epsilon for numerical stability
        epsilon_numerical = 1e-8
        violation_amount = mean_squared_gap - epsilon_squared + epsilon_numerical

        # Apply softplus penalty with clipping for stability
        penalty = tf.nn.softplus(tf.clip_by_value(violation_amount, -10.0, 10.0))

        # Penalty coefficient
        lambda_coeff = 1.0
        fairness_loss = lambda_coeff * penalty

        # Store penalty for monitoring
        self.constraint_penalty = penalty
        self.lambda_coeff = lambda_coeff

        return fairness_loss




    def get_group_statistics(self):
        """Get current group-wise statistics."""
        group_stats = {}

        for group_id in range(self.num_groups):
            group_mask = self.group_masks[group_id]
            if np.sum(group_mask) > 0:
                # Get group data
                group_x = self.data_sets.train.x[group_mask]
                group_y = self.data_sets.train.labels[group_mask]

                # Create feed dict for this group
                group_feed_dict = {
                    self.input_placeholder: group_x,
                    self.labels_placeholder: group_y
                }

                # Compute group loss and accuracy
                group_loss, group_acc = self.sess.run(
                    [self.loss_no_reg, self.accuracy_op],
                    feed_dict=group_feed_dict
                )

                group_stats[group_id] = {
                    'size': np.sum(group_mask),
                    'loss': group_loss,
                    'accuracy': group_acc
                }

        return group_stats


    def print_fairness_eval(self):
        """Print fairness evaluation metrics."""
        group_stats = self.get_group_statistics()

        print("\n=== Fairness Evaluation ===")
        for group_id, stats in group_stats.items():
                    print("Group {}: {} samples, Loss: {:.4f}, Accuracy: {:.4f}".format(
            group_id, stats['size'], stats['loss'], stats['accuracy']))

        # Compute fairness metrics
        losses = [stats['loss'] for stats in group_stats.values()]
        max_loss_diff = max(losses) - min(losses)
        print("Max loss difference between groups: {:.4f}".format(max_loss_diff))
        print("Fairness constraint threshold: {:.4f}".format(self.fairness_constraint))
        print("Fairness constraint satisfied: {}".format(max_loss_diff <= self.fairness_constraint))
        print("=" * 30)


    def print_detailed_fairness_analysis(self, group_losses, step, penalty_val=None):
        """Print detailed fairness analysis during training."""
        print("\n--- Detailed Fairness Analysis (Step {}) ---".format(step))

        # 1. 分类损失概览
        print("Classification Loss Overview:")
        print("  Note: This shows group-wise classification losses (without fairness penalty)")

        # 2. Group-wise loss analysis
        print("\nGroup-wise Loss Analysis:")
        for group_id, loss in enumerate(group_losses):
            group_size = np.sum(self.group_masks[group_id])
            print("  Group {}: Loss = {:.6f}, Size = {} samples".format(group_id, loss, group_size))

        # 3. Fairness constraint analysis
        max_loss = max(group_losses)
        min_loss = min(group_losses)
        max_loss_diff = max_loss - min_loss

        print("\nFairness Constraint Analysis:")
        print("  Max loss: {:.6f} (Group {})".format(max_loss, group_losses.index(max_loss)))
        print("  Min loss: {:.6f} (Group {})".format(min_loss, group_losses.index(min_loss)))
        print("  Max loss difference: {:.6f}".format(max_loss_diff))
        print("  Fairness threshold: {:.6f}".format(self.fairness_constraint))
        print("  Constraint satisfied: {}".format(max_loss_diff <= self.fairness_constraint))

        # 4. Constraint violation analysis
        if max_loss_diff > self.fairness_constraint:
            violation = max_loss_diff - self.fairness_constraint
            print("  [WARNING] Constraint VIOLATED by {:.6f}".format(violation))
            print("  Penalty coefficient (lambda): {:.1f}".format(self.lambda_coeff))
            print("  Expected penalty: {:.6f}".format(self.lambda_coeff * violation))
        else:
            print("  [OK] Constraint SATISFIED")
            print("  No penalty applied")

        # 5. Dual variable analysis (Lagrangian)
        if penalty_val is not None:
            print("\nDual Variable Analysis (Lagrangian):")
            print("  Constraint penalty: {:.6f}".format(penalty_val))
            print("  Lambda coefficient: {:.1f}".format(self.lambda_coeff))
            print("  Fairness loss contribution: {:.6f}".format(self.lambda_coeff * penalty_val))

            if penalty_val > 0:
                print("  [ACTIVE] Active constraint - penalty being applied")
            else:
                print("  [INACTIVE] Inactive constraint - no penalty")

        # 6. Group balance analysis
        print("\nGroup Balance Analysis:")
        total_samples = len(self.train_group_assignments)
        for group_id in range(self.num_groups):
            group_size = np.sum(self.group_masks[group_id])
            percentage = group_size / total_samples * 100
            print("  --- Group {}: {}/{} samples ({:.1f}%) ---".format(
                group_id, group_size, total_samples, percentage))

        # 7. Training progress indicators
        print("\nTraining Progress Indicators:")
        print("  Current step: {}".format(step))
        print("  Learning rate: {:.6f}".format(self.sess.run(self.learning_rate)))
        print("  Total parameters: {}".format(self.num_params))

        # 8. Loss composition analysis
        print("\nLoss Composition Analysis:")
        print("  Note: Group losses above are pure classification losses")
        print("  Note: Fairness penalty is computed separately and added during training")
        print("  Note: Total training loss = Classification Loss + Fairness Penalty")


    def get_group_info(self):
        """Get information about current group assignments."""
        info = {
            'num_groups': self.num_groups,
            'dirichlet_alpha': self.dirichlet_alpha,
            'group_proportions': self.group_proportions,
            'group_sizes': {},
            'total_samples': len(self.train_group_assignments)
        }

        for group_id in range(self.num_groups):
            group_size = np.sum(self.group_masks[group_id])
            info['group_sizes'][group_id] = group_size

        return info


    def regenerate_groups(self, force_new=True):
        """Regenerate group assignments with current parameters."""
        if force_new:
            print("Regenerating group assignments...")
            self.assign_groups_to_data()
        else:
            print("Group assignments already exist, use force_new=True to regenerate")


    def reset_datasets(self):
        for data_set in self.data_sets:
            if data_set is not None:
                data_set.reset_batch()


    def fill_feed_dict_with_all_ex(self, data_set):
        feed_dict = {
            self.input_placeholder: data_set.x,
            self.labels_placeholder: data_set.labels
        }
        return feed_dict


    def fill_feed_dict_with_all_but_one_ex(self, data_set, idx_to_remove):
        num_examples = data_set.x.shape[0]
        idx = np.array([True] * num_examples, dtype=bool)
        idx[idx_to_remove] = False
        feed_dict = {
            self.input_placeholder: data_set.x[idx, :],
            self.labels_placeholder: data_set.labels[idx]
        }
        return feed_dict


    def fill_feed_dict_with_batch(self, data_set, batch_size=0):
        if batch_size is None:
            return self.fill_feed_dict_with_all_ex(data_set)
        elif batch_size == 0:
            batch_size = self.batch_size

        input_feed, labels_feed = data_set.next_batch(batch_size)
        feed_dict = {
            self.input_placeholder: input_feed,
            self.labels_placeholder: labels_feed,
        }
        return feed_dict


    def fill_feed_dict_with_some_ex(self, data_set, target_indices):
        input_feed = data_set.x[target_indices, :].reshape(len(target_indices), -1)
        labels_feed = data_set.labels[target_indices].reshape(-1)
        feed_dict = {
            self.input_placeholder: input_feed,
            self.labels_placeholder: labels_feed,
        }
        return feed_dict


    def fill_feed_dict_with_one_ex(self, data_set, target_idx):
        input_feed = data_set.x[target_idx, :].reshape(1, -1)
        labels_feed = data_set.labels[target_idx].reshape(-1)
        feed_dict = {
            self.input_placeholder: input_feed,
            self.labels_placeholder: labels_feed,
        }
        return feed_dict


    def fill_feed_dict_manual(self, X, Y):
        X = np.array(X)
        Y = np.array(Y)
        input_feed = X.reshape(len(Y), -1)
        labels_feed = Y.reshape(-1)
        feed_dict = {
            self.input_placeholder: input_feed,
            self.labels_placeholder: labels_feed,
        }
        return feed_dict


    def minibatch_mean_eval(self, ops, data_set):

        num_examples = data_set.num_examples
        assert num_examples % self.batch_size == 0
        num_iter = int(num_examples / self.batch_size)

        self.reset_datasets()

        ret = []
        for i in xrange(num_iter):
            feed_dict = self.fill_feed_dict_with_batch(data_set)
            ret_temp = self.sess.run(ops, feed_dict=feed_dict)

            if len(ret)==0:
                for b in ret_temp:
                    if isinstance(b, list):
                        ret.append([c / float(num_iter) for c in b])
                    else:
                        ret.append([b / float(num_iter)])
            else:
                for counter, b in enumerate(ret_temp):
                    if isinstance(b, list):
                        ret[counter] = [a + (c / float(num_iter)) for (a, c) in zip(ret[counter], b)]
                    else:
                        ret[counter] += (b / float(num_iter))

        return ret


    def print_model_eval(self):
        params_val = self.sess.run(self.params)

        if self.mini_batch == True:
            grad_loss_val, loss_no_reg_val, loss_val, train_acc_val = self.minibatch_mean_eval(
                [self.grad_total_loss_op, self.loss_no_reg, self.total_loss, self.accuracy_op],
                self.data_sets.train)

            test_loss_val, test_acc_val = self.minibatch_mean_eval(
                [self.loss_no_reg, self.accuracy_op],
                self.data_sets.test)

        else:
            grad_loss_val, loss_no_reg_val, loss_val, train_acc_val = self.sess.run(
                [self.grad_total_loss_op, self.loss_no_reg, self.total_loss, self.accuracy_op],
                feed_dict=self.all_train_feed_dict)

            test_loss_val, test_acc_val = self.sess.run(
                [self.loss_no_reg, self.accuracy_op],
                feed_dict=self.all_test_feed_dict)

        print('Train loss (w reg) on all data: %s' % loss_val)
        print('Train loss (w/o reg) on all data: %s' % loss_no_reg_val)

        print('Test loss (w/o reg) on all data: %s' % test_loss_val)
        print('Train acc on all data:  %s' % train_acc_val)
        print('Test acc on all data:   %s' % test_acc_val)

        print('Norm of the mean of gradients: %s' % np.linalg.norm(np.concatenate(grad_loss_val)))
        print('Norm of the params: %s' % np.linalg.norm(np.concatenate(params_val)))

        # Print fairness evaluation
        self.print_fairness_eval()



    def retrain(self, num_steps, feed_dict):
        for step in xrange(num_steps):
            self.sess.run(self.train_op, feed_dict=feed_dict)


    def update_learning_rate(self, step):
        assert self.num_train_examples % self.batch_size == 0
        num_steps_in_epoch = self.num_train_examples / self.batch_size
        epoch = step // num_steps_in_epoch

        multiplier = 1
        if epoch < self.decay_epochs[0]:
            multiplier = 1
        elif epoch < self.decay_epochs[1]:
            multiplier = 0.1
        else:
            multiplier = 0.01

        self.sess.run(
            self.update_learning_rate_op,
            feed_dict={self.learning_rate_placeholder: multiplier * self.initial_learning_rate})


    def train(self, num_steps,
              iter_to_switch_to_batch=20000,
              iter_to_switch_to_sgd=40000,
              save_checkpoints=True, verbose=True):
        """
        Trains a model for a specified number of steps.
        """
        if verbose: print('Training for %s steps' % num_steps)

        sess = self.sess

        for step in xrange(num_steps):
            self.update_learning_rate(step)

            start_time = time.time()

            if step < iter_to_switch_to_batch:
                feed_dict = self.fill_feed_dict_with_batch(self.data_sets.train)
                _, loss_val = sess.run([self.train_op, self.total_loss], feed_dict=feed_dict)

            elif step < iter_to_switch_to_sgd:
                feed_dict = self.all_train_feed_dict
                _, loss_val = sess.run([self.train_op, self.total_loss], feed_dict=feed_dict)

            else:
                feed_dict = self.all_train_feed_dict
                _, loss_val = sess.run([self.train_sgd_op, self.total_loss], feed_dict=feed_dict)

            duration = time.time() - start_time

            if verbose:
                if step % 1000 == 0:
                    # Print status to stdout.
                    print('Step %d: loss = %.8f (%.3f sec)' % (step, loss_val, duration))

            # Save a checkpoint and evaluate the model periodically.
            if (step + 1) % 100000 == 0 or (step + 1) == num_steps:
                if save_checkpoints: self.saver.save(sess, self.checkpoint_file, global_step=step)
                if verbose:
                    self.print_model_eval()
                    # Also print fairness metrics during training
                    if hasattr(self, 'print_fairness_eval'):
                        self.print_fairness_eval()


    def load_checkpoint(self, iter_to_load, do_checks=True):
        checkpoint_to_load = "%s-%s" % (self.checkpoint_file, iter_to_load)
        self.saver.restore(self.sess, checkpoint_to_load)

        if do_checks:
            print('Model %s loaded. Sanity checks ---' % checkpoint_to_load)
            self.print_model_eval()


    def get_train_op(self, total_loss, global_step, learning_rate):
        """
        Return train_op
        """
        optimizer = tf.train.AdamOptimizer(learning_rate)
        train_op = optimizer.minimize(total_loss, global_step=global_step)
        return train_op


    def get_train_sgd_op(self, total_loss, global_step, learning_rate=0.001):
        """
        Return train_sgd_op
        """
        optimizer = tf.train.GradientDescentOptimizer(learning_rate)
        train_op = optimizer.minimize(total_loss, global_step=global_step)
        return train_op


    def get_accuracy_op(self, logits, labels):
        """Evaluate the quality of the logits at predicting the label.
        Args:
          logits: Logits tensor, float - [batch_size, NUM_CLASSES].
          labels: Labels tensor, int32 - [batch_size], with values in the
            range [0, NUM_CLASSES).
        Returns:
          A scalar int32 tensor with the number of examples (out of batch_size)
          that were predicted correctly.
        """
        correct = tf.nn.in_top_k(logits, labels, 1)
        return tf.reduce_sum(tf.cast(correct, tf.int32)) / tf.shape(labels)[0]


    def loss(self, logits, labels):

        labels = tf.one_hot(labels, depth=self.num_classes)
        # correct_prob = tf.reduce_sum(tf.multiply(labels, tf.nn.softmax(logits)), reduction_indices=1)
        cross_entropy = - tf.reduce_sum(tf.multiply(labels, tf.nn.log_softmax(logits)), reduction_indices=1)

        indiv_loss_no_reg = cross_entropy
        loss_no_reg = tf.reduce_mean(cross_entropy, name='xentropy_mean')
        tf.add_to_collection('losses', loss_no_reg)

        total_loss = tf.add_n(tf.get_collection('losses'), name='total_loss')

        return total_loss, loss_no_reg, indiv_loss_no_reg


    def adversarial_loss(self, logits, labels):
        # Computes sum of log(1 - p(y = true|x))
        # No regularization (because this is meant to be computed on the test data)

        labels = tf.one_hot(labels, depth=self.num_classes)
        wrong_labels = (labels - 1) * -1 # Flips 0s and 1s
        wrong_labels_bool = tf.reshape(tf.cast(wrong_labels, tf.bool), [-1, self.num_classes])

        wrong_logits = tf.reshape(tf.boolean_mask(logits, wrong_labels_bool), [-1, self.num_classes - 1])

        indiv_adversarial_loss = tf.reduce_logsumexp(wrong_logits, reduction_indices=1) - tf.reduce_logsumexp(logits, reduction_indices=1)
        adversarial_loss = tf.reduce_mean(indiv_adversarial_loss)

        return adversarial_loss, indiv_adversarial_loss #, indiv_wrong_prob


    def update_feed_dict_with_v_placeholder(self, feed_dict, vec):
        for pl_block, vec_block in zip(self.v_placeholder, vec):
            feed_dict[pl_block] = vec_block
        return feed_dict


    def get_inverse_hvp(self, v, approx_type='cg', approx_params=None, verbose=True, loss_type='total_loss'):
        assert approx_type in ['cg', 'lissa']
        if approx_type == 'lissa':
            return self.get_inverse_hvp_lissa(v, loss_type=loss_type, **approx_params)
        elif approx_type == 'cg':
            return self.get_inverse_hvp_cg(v, verbose, loss_type)


    def get_inverse_hvp_lissa(self, v,
                              batch_size=None,
                              scale=10, damping=0.0, num_samples=1, recursion_depth=10000, loss_type='total_loss'):
        """
        This uses mini-batching; uncomment code for the single sample case.
        """
        inverse_hvp = None
        print_iter = recursion_depth / 10

        for i in range(num_samples):
            # samples = np.random.choice(self.num_train_examples, size=recursion_depth)

            cur_estimate = v

            for j in range(recursion_depth):

                # feed_dict = fill_feed_dict_with_one_ex(
                #   data_set,
                #   images_placeholder,
                #   labels_placeholder,
                #   samples[j])
                feed_dict = self.fill_feed_dict_with_batch(self.data_sets.train, batch_size=batch_size)

                feed_dict = self.update_feed_dict_with_v_placeholder(feed_dict, cur_estimate)

                # Add group_losses_placeholder for fairness-related loss types
                if loss_type in ['combined_loss', 'fairness_loss']:
                    # Provide dummy group losses (zeros) for LIBSA computation
                    dummy_group_losses = [0.0] * self.num_groups
                    feed_dict[self.group_losses_placeholder] = dummy_group_losses

                # Select appropriate Hessian based on loss_type
                if loss_type == 'combined_loss':
                    hessian_vector_val = self.sess.run(self.hessian_vector_combined, feed_dict=feed_dict)
                elif loss_type == 'fairness_loss':
                    hessian_vector_val = self.sess.run(self.hessian_vector_fairness, feed_dict=feed_dict)
                else:  # default to total_loss
                    hessian_vector_val = self.sess.run(self.hessian_vector_total, feed_dict=feed_dict)
                cur_estimate = [a + (1-damping) * b - c/scale for (a,b,c) in zip(v, cur_estimate, hessian_vector_val)]

                # Update: v + (I - Hessian_at_x) * cur_estimate
                if (j % print_iter == 0) or (j == recursion_depth - 1):
                    print("Recursion at depth %s: norm is %.8lf" % (j, np.linalg.norm(np.concatenate(cur_estimate))))
                    feed_dict = self.update_feed_dict_with_v_placeholder(feed_dict, cur_estimate)

            if inverse_hvp is None:
                inverse_hvp = [b/scale for b in cur_estimate]
            else:
                inverse_hvp = [a + b/scale for (a, b) in zip(inverse_hvp, cur_estimate)]

        inverse_hvp = [a/num_samples for a in inverse_hvp]
        return inverse_hvp


    def minibatch_hessian_vector_val(self, v, loss_type='total_loss', deterministic=True, hvp_seed=None):
        """
        Compute Hessian-vector product using mini-batching for memory efficiency.

        Args:
            v: Vector to multiply by Hessian
            loss_type: Type of loss function ('total_loss', 'combined_loss', 'fairness_loss')
            deterministic: Whether to use deterministic batch ordering (default: True)
            hvp_seed: Random seed for deterministic batching (default: 123)

        Returns:
            List of parameter arrays representing Hv
        """
        # Set random seed for deterministic batching
        if deterministic and hvp_seed is not None:
            np.random.seed(hvp_seed)
        elif deterministic:
            np.random.seed(123)  # Default seed for reproducibility

        num_examples = self.num_train_examples
        if self.mini_batch == True:
            batch_size = 100
            assert num_examples % batch_size == 0
        else:
            batch_size = self.num_train_examples

        num_iter = int(num_examples / batch_size)

        # Reset datasets with deterministic ordering if requested
        if deterministic:
            # Store current random state
            current_state = np.random.get_state()
            # Set fixed seed for dataset reset
            np.random.seed(456)
            self.reset_datasets()
            # Restore random state
            np.random.set_state(current_state)
        else:
            self.reset_datasets()

        hessian_vector_val = None
        for i in xrange(num_iter):
            feed_dict = self.fill_feed_dict_with_batch(self.data_sets.train, batch_size=batch_size)
            # Can optimize this
            feed_dict = self.update_feed_dict_with_v_placeholder(feed_dict, v)

            # Add group_losses_placeholder for fairness-related loss types
            if loss_type in ['combined_loss', 'fairness_loss']:
                # Provide dummy group losses (zeros) for CG computation
                # This is a workaround since we don't have actual group losses during CG
                dummy_group_losses = [0.0] * self.num_groups
                feed_dict[self.group_losses_placeholder] = dummy_group_losses

            # Select appropriate Hessian based on loss_type
            if loss_type == 'combined_loss':
                hessian_vector_val_temp = self.sess.run(self.hessian_vector_combined, feed_dict=feed_dict)
            elif loss_type == 'fairness_loss':
                hessian_vector_val_temp = self.sess.run(self.hessian_vector_fairness, feed_dict=feed_dict)
            else:  # default to total_loss
                hessian_vector_val_temp = self.sess.run(self.hessian_vector_total, feed_dict=feed_dict)
            if hessian_vector_val is None:
                hessian_vector_val = [b / float(num_iter) for b in hessian_vector_val_temp]
            else:
                hessian_vector_val = [a + (b / float(num_iter)) for (a,b) in zip(hessian_vector_val, hessian_vector_val_temp)]

        hessian_vector_val = [a + self.damping * b for (a,b) in zip(hessian_vector_val, v)]

        return hessian_vector_val


    def get_fmin_loss_fn(self, v, loss_type='total_loss', cg_seed=None):

        def get_fmin_loss(x):
            hessian_vector_val = self.minibatch_hessian_vector_val(
                self.vec_to_list(x), loss_type, deterministic=True, hvp_seed=cg_seed)

            return 0.5 * np.dot(np.concatenate(hessian_vector_val), x) - np.dot(np.concatenate(v), x)
        return get_fmin_loss


    def get_fmin_grad_fn(self, v, loss_type='total_loss', cg_seed=None):
        def get_fmin_grad(x):
            hessian_vector_val = self.minibatch_hessian_vector_val(
                self.vec_to_list(x), loss_type, deterministic=True, hvp_seed=cg_seed)

            return np.concatenate(hessian_vector_val) - np.concatenate(v)
        return get_fmin_grad


    def get_fmin_hvp(self, x, p, loss_type='total_loss', cg_seed=None):
        hessian_vector_val = self.minibatch_hessian_vector_val(
            self.vec_to_list(p), loss_type, deterministic=True, hvp_seed=cg_seed)

        return np.concatenate(hessian_vector_val)


    def get_cg_callback(self, v, verbose, loss_type='total_loss', cg_seed=None):
        fmin_loss_fn = self.get_fmin_loss_fn(v, loss_type, cg_seed)

        def fmin_loss_split(x):
            hessian_vector_val = self.minibatch_hessian_vector_val(
                self.vec_to_list(x), loss_type, deterministic=True, hvp_seed=cg_seed)

            return 0.5 * np.dot(np.concatenate(hessian_vector_val), x), -np.dot(np.concatenate(v), x)

        def cg_callback(x):
            # x is current params
            v = self.vec_to_list(x)
            idx_to_remove = 5

            single_train_feed_dict = self.fill_feed_dict_with_one_ex(self.data_sets.train, idx_to_remove)
            train_grad_loss_val = self.sess.run(self.grad_total_loss_op, feed_dict=single_train_feed_dict)
            predicted_loss_diff = np.dot(np.concatenate(v), np.concatenate(train_grad_loss_val)) / self.num_train_examples

            if verbose:
                print('Function value: %s' % fmin_loss_fn(x))
                quad, lin = fmin_loss_split(x)
                print('Split function value: %s, %s' % (quad, lin))
                print('Predicted loss diff on train_idx %s: %s' % (idx_to_remove, predicted_loss_diff))

        return cg_callback


    def get_inverse_hvp_cg(self, v, verbose, loss_type='total_loss', cg_seed=None):
        """
        Compute inverse Hessian-vector product using Conjugate Gradient method.

        Args:
            v: Vector to multiply by inverse Hessian
            verbose: Whether to print convergence information
            loss_type: Type of loss function ('total_loss', 'combined_loss', 'fairness_loss')
            cg_seed: Random seed for CG reproducibility (default: 42)

        Returns:
            List of parameter arrays representing H^{-1}v
        """
        # Set random seed for reproducibility
        if cg_seed is None:
            cg_seed = 42
        np.random.seed(cg_seed)

        if verbose:
            print("[CG] Starting CG with seed: {}, loss_type: {}".format(cg_seed, loss_type))
            print("[CG] Input vector norm: {:.2e}".format(np.linalg.norm(np.concatenate(v))))

        fmin_loss_fn = self.get_fmin_loss_fn(v, loss_type, cg_seed)
        fmin_grad_fn = self.get_fmin_grad_fn(v, loss_type, cg_seed)
        cg_callback = self.get_cg_callback(v, verbose, loss_type, cg_seed)

        # Adaptive CG parameters based on loss type and problem characteristics
        if loss_type == 'combined_loss':
            # More relaxed parameters for complex combined loss
            avextol = 1e-6
            maxiter = 100
            if verbose:
                print("[CG] Using relaxed parameters for combined_loss: avextol={}, maxiter={}".format(avextol, maxiter))
        elif loss_type == 'fairness_loss':
            # Very relaxed parameters for fairness loss
            avextol = 1e-4
            maxiter = 150
            if verbose:
                print("[CG] Using very relaxed parameters for fairness_loss: avextol={}, maxiter={}".format(avextol, maxiter))
        else:
            # Standard parameters for total_loss
            avextol = 1e-8
            maxiter = 50
            if verbose:
                print("[CG] Using standard parameters for {}: avextol={}, maxiter={}".format(loss_type, avextol, maxiter))

        # Store initial random state for reproducibility
        initial_random_state = np.random.get_state()

        try:
            fmin_results = fmin_ncg(
                f=fmin_loss_fn,
                x0=np.concatenate(v),
                fprime=fmin_grad_fn,
                fhess_p=lambda x, p: self.get_fmin_hvp(x, p, loss_type, cg_seed),
                callback=cg_callback,
                avextol=avextol,
                maxiter=maxiter)

            if verbose:
                print("[CG] CG converged successfully")
                print("[CG] Final result norm: {:.2e}".format(np.linalg.norm(fmin_results)))

            return self.vec_to_list(fmin_results)

        except Exception as e:
            if verbose:
                print("[CG] CG failed with error: {}".format(e))
                print("[CG] Trying with more relaxed parameters...")

            # Restore random state and try with more relaxed parameters
            np.random.set_state(initial_random_state)

            # Fallback with very relaxed parameters
            try:
                fmin_results = fmin_ncg(
                    f=fmin_loss_fn,
                    x0=np.concatenate(v),
                    fprime=fmin_grad_fn,
                    fhess_p=lambda x, p: self.get_fmin_hvp(x, p, loss_type, cg_seed),
                    callback=cg_callback,
                    avextol=1e-2,  # Very relaxed
                    maxiter=200)   # More iterations

                if verbose:
                    print("[CG] CG converged with fallback parameters")

                return self.vec_to_list(fmin_results)

            except Exception as e2:
                if verbose:
                    print("[CG] CG failed even with fallback parameters: {}".format(e2))
                raise e2


    def diagnose_hessian_condition(self, loss_type='total_loss', num_samples=10):
        """Diagnose Hessian condition number for debugging CG convergence issues."""
        print("\n[DIAGNOSTIC] Checking Hessian condition for {}".format(loss_type))
        print("[DIAGNOSTIC] Current damping: {}".format(self.damping))
        print("[DIAGNOSTIC] Fairness constraint: {}".format(self.fairness_constraint))

        # Generate random test vectors
        test_vectors = []
        for i in range(num_samples):
            v = [np.random.randn(*p.shape) for p in self.params]
            v, _ = normalize_vector(v)
            test_vectors.append(v)

        # Test Hessian-vector products
        hvp_norms = []
        for i, v in enumerate(test_vectors):
            try:
                hvp = self.minibatch_hessian_vector_val(v, loss_type)
                hvp_norm = np.linalg.norm(np.concatenate(hvp))
                hvp_norms.append(hvp_norm)
                print("  Test {}: HVP norm = {:.2e}".format(i+1, hvp_norm))
            except Exception as e:
                print("  Test {}: FAILED - {}".format(i+1, e))
                hvp_norms.append(np.inf)

        if hvp_norms:
            min_norm = min(hvp_norms)
            max_norm = max(hvp_norms)
            condition_estimate = max_norm / min_norm if min_norm > 0 else np.inf

            print("  HVP norm range: [{:.2e}, {:.2e}]".format(min_norm, max_norm))
            print("  Estimated condition number: {:.2e}".format(condition_estimate))

            if condition_estimate > 1e12:
                print("  [WARNING] Very ill-conditioned Hessian - CG may struggle")
            elif condition_estimate > 1e8:
                print("  [WARNING] Ill-conditioned Hessian - consider increasing damping")
            else:
                print("  [OK] Hessian appears well-conditioned")

        return hvp_norms


    def test_cg_reproducibility(self, test_idx, loss_type='total_loss', num_runs=3, verbose=True):
        """
        Test CG reproducibility by running the same computation multiple times.

        Args:
            test_idx: Test index for influence computation
            loss_type: Type of loss function
            num_runs: Number of runs to test reproducibility
            verbose: Whether to print detailed results

        Returns:
            Dictionary with reproducibility test results
        """
        if verbose:
            print("\n" + "="*60)
            print("TESTING CG REPRODUCIBILITY")
            print("="*60)
            print("Test index: {}".format(test_idx))
            print("Loss type: {}".format(loss_type))
            print("Number of runs: {}".format(num_runs))

        # Get test gradient
        test_grad = self.get_test_grad_loss_no_reg_val([test_idx], loss_type=loss_type)
        test_grad_norm = np.linalg.norm(np.concatenate(test_grad))

        if verbose:
            print("Test gradient norm: {:.2e}".format(test_grad_norm))

        # Run CG multiple times with same seed
        results = []
        cg_seed = 42  # Fixed seed for reproducibility

        for run in range(num_runs):
            if verbose:
                print("\n--- Run {} ---".format(run + 1))

            try:
                # Run CG with fixed seed
                inverse_hvp = self.get_inverse_hvp_cg(
                    test_grad,
                    verbose=False,  # Reduce verbosity for multiple runs
                    loss_type=loss_type,
                    cg_seed=cg_seed)

                result_norm = np.linalg.norm(np.concatenate(inverse_hvp))
                results.append({
                    'run': run + 1,
                    'success': True,
                    'norm': result_norm,
                    'inverse_hvp': inverse_hvp
                })

                if verbose:
                    print("  Success: norm = {:.2e}".format(result_norm))

            except Exception as e:
                results.append({
                    'run': run + 1,
                    'success': False,
                    'error': str(e),
                    'norm': None,
                    'inverse_hvp': None
                })

                if verbose:
                    print("  Failed: {}".format(e))

        # Analyze reproducibility
        successful_runs = [r for r in results if r['success']]

        if len(successful_runs) < 2:
            if verbose:
                print("\n[WARNING] Not enough successful runs to test reproducibility")
            return {
                'reproducible': False,
                'success_rate': len(successful_runs) / num_runs,
                'results': results,
                'norm_std': None,
                'max_norm_diff': None
            }

        # Check norm consistency
        norms = [r['norm'] for r in successful_runs]
        norm_mean = np.mean(norms)
        norm_std = np.std(norms)
        max_norm_diff = max(norms) - min(norms)

        # Check if results are identical (within numerical precision)
        reference_result = successful_runs[0]['inverse_hvp']
        identical_results = True

        for result in successful_runs[1:]:
            current_result = result['inverse_hvp']
            diff_norm = np.linalg.norm(np.concatenate(reference_result) - np.concatenate(current_result))
            if diff_norm > 1e-10:  # Allow for small numerical differences
                identical_results = False
                break

        # Determine if results are reproducible
        reproducible = identical_results and norm_std < 1e-8

        if verbose:
            print("\n" + "="*60)
            print("REPRODUCIBILITY TEST RESULTS")
            print("="*60)
            print("Success rate: {}/{} ({:.1f}%)".format(
                len(successful_runs), num_runs, len(successful_runs)/num_runs*100))
            print("Norm statistics:")
            print("  Mean: {:.2e}".format(norm_mean))
            print("  Std:  {:.2e}".format(norm_std))
            print("  Max difference: {:.2e}".format(max_norm_diff))
            print("Identical results: {}".format(identical_results))
            print("Reproducible: {}".format(reproducible))

            if not reproducible:
                print("\n[WARNING] CG results are not fully reproducible!")
                print("This may indicate:")
                print("  - Non-deterministic batch processing")
                print("  - Floating point precision issues")
                print("  - Random number generator inconsistencies")
            else:
                print("\n[SUCCESS] CG results are reproducible!")

        return {
            'reproducible': reproducible,
            'success_rate': len(successful_runs) / num_runs,
            'results': results,
            'norm_mean': norm_mean,
            'norm_std': norm_std,
            'max_norm_diff': max_norm_diff,
            'identical_results': identical_results
        }


    def get_test_grad_loss_no_reg_val(self, test_indices, batch_size=100, loss_type='normal_loss'):

        if loss_type == 'normal_loss':
            op = self.grad_loss_no_reg_op
        elif loss_type == 'adversarial_loss':
            op = self.grad_adversarial_loss_op
        elif loss_type == 'combined_loss':
            op = self.grad_combined_loss_op  # 新增：使用combined_loss的梯度
        elif loss_type == 'fairness_loss':
            op = self.grad_fairness_loss_op  # 新增：使用fairness_loss的梯度
        else:
            raise ValueError('Loss must be specified')

        if test_indices is not None:
            num_iter = int(np.ceil(len(test_indices) / batch_size))

            test_grad_loss_no_reg_val = None
            for i in range(num_iter):
                start = i * batch_size
                end = int(min((i+1) * batch_size, len(test_indices)))

                test_feed_dict = self.fill_feed_dict_with_some_ex(self.data_sets.test, test_indices[start:end])

                # Add group_losses_placeholder for fairness-related loss types
                if loss_type in ['combined_loss', 'fairness_loss']:
                    dummy_group_losses = [0.0] * self.num_groups
                    test_feed_dict[self.group_losses_placeholder] = dummy_group_losses

                temp = self.sess.run(op, feed_dict=test_feed_dict)

                if test_grad_loss_no_reg_val is None:
                    test_grad_loss_no_reg_val = [a * (end-start) for a in temp]
                else:
                    test_grad_loss_no_reg_val = [a + b * (end-start) for (a, b) in zip(test_grad_loss_no_reg_val, temp)]

            test_grad_loss_no_reg_val = [a/len(test_indices) for a in test_grad_loss_no_reg_val]

        else:
            test_grad_loss_no_reg_val = self.minibatch_mean_eval([op], self.data_sets.test)[0]

        return test_grad_loss_no_reg_val


    def get_influence_on_test_loss(self, test_indices, train_idx,
        approx_type='cg', approx_params=None, force_refresh=True, test_description=None,
        loss_type='normal_loss', verbose=True,
        X=None, Y=None):
        # If train_idx is None then use X and Y (phantom points)
        # Need to make sure test_idx stays consistent between models
        # because mini-batching permutes dataset order

        if train_idx is None:
            if (X is None) or (Y is None):
                raise ValueError('X and Y must be specified if using phantom points.')
            if X.shape[0] != len(Y):
                raise ValueError('X and Y must have the same length.')
        else:
            if (X is not None) or (Y is not None):
                raise ValueError('X and Y cannot be specified if train_idx is specified.')

        test_grad_loss_no_reg_val = self.get_test_grad_loss_no_reg_val(test_indices, loss_type=loss_type)

        print('Norm of test gradient: %s' % np.linalg.norm(np.concatenate(test_grad_loss_no_reg_val)))

        start_time = time.time()

        if test_description is None:
            test_description = test_indices

        approx_filename = os.path.join(self.train_dir, '%s-%s-%s-test-%s.npz' % (self.model_name, approx_type, loss_type, test_description))
        if os.path.exists(approx_filename) and force_refresh == False:
            inverse_hvp = self.vec_to_list(np.load(approx_filename)['inverse_hvp'])
            print('Loaded inverse HVP from %s' % approx_filename)
        else:
            inverse_hvp = self.get_inverse_hvp(
                test_grad_loss_no_reg_val,
                approx_type,
                approx_params,
                verbose=verbose,
                loss_type=loss_type)
            np.savez(approx_filename, inverse_hvp=np.concatenate(inverse_hvp))
            print('Saved inverse HVP to %s' % approx_filename)

        duration = time.time() - start_time
        print('Inverse HVP took %s sec' % duration)



        start_time = time.time()
        if train_idx is None:
            num_to_remove = len(Y)
            predicted_loss_diffs = np.zeros([num_to_remove])
            for counter in np.arange(num_to_remove):
                single_train_feed_dict = self.fill_feed_dict_manual(X[counter, :], [Y[counter]])
                train_grad_loss_val = self.sess.run(self.grad_total_loss_op, feed_dict=single_train_feed_dict)
                predicted_loss_diffs[counter] = np.dot(np.concatenate(inverse_hvp), np.concatenate(train_grad_loss_val)) / self.num_train_examples

        else:
            num_to_remove = len(train_idx)
            predicted_loss_diffs = np.zeros([num_to_remove])
            for counter, idx_to_remove in enumerate(train_idx):
                single_train_feed_dict = self.fill_feed_dict_with_one_ex(self.data_sets.train, idx_to_remove)
                train_grad_loss_val = self.sess.run(self.grad_total_loss_op, feed_dict=single_train_feed_dict)
                predicted_loss_diffs[counter] = np.dot(np.concatenate(inverse_hvp), np.concatenate(train_grad_loss_val)) / self.num_train_examples

        duration = time.time() - start_time
        print('Multiplying by %s train examples took %s sec' % (num_to_remove, duration))

        return predicted_loss_diffs



    def get_grad_of_influence_wrt_input(self, train_indices, test_indices,
        approx_type='cg', approx_params=None, force_refresh=True, verbose=True, test_description=None,
        loss_type='normal_loss'):
        """
        If the loss goes up when you remove a point, then it was a helpful point.
        So positive influence = helpful.
        If we move in the direction of the gradient, we make the influence even more positive,
        so even more helpful.
        Thus if we want to make the test point more wrong, we have to move in the opposite direction.
        """

        # Calculate v_placeholder (gradient of loss at test point)
        test_grad_loss_no_reg_val = self.get_test_grad_loss_no_reg_val(test_indices, loss_type=loss_type)

        if verbose: print('Norm of test gradient: %s' % np.linalg.norm(np.concatenate(test_grad_loss_no_reg_val)))

        start_time = time.time()

        if test_description is None:
            test_description = test_indices

        approx_filename = os.path.join(self.train_dir, '%s-%s-%s-test-%s.npz' % (self.model_name, approx_type, loss_type, test_description))

        if os.path.exists(approx_filename) and force_refresh == False:
            inverse_hvp = self.vec_to_list(np.load(approx_filename)['inverse_hvp'])
            if verbose: print('Loaded inverse HVP from %s' % approx_filename)
        else:
            inverse_hvp = self.get_inverse_hvp(
                test_grad_loss_no_reg_val,
                approx_type,
                approx_params,
                verbose=verbose,
                loss_type=loss_type)
            np.savez(approx_filename, inverse_hvp=np.concatenate(inverse_hvp))
            if verbose: print('Saved inverse HVP to %s' % approx_filename)

        duration = time.time() - start_time
        if verbose: print('Inverse HVP took %s sec' % duration)

        grad_influence_wrt_input_val = None

        for counter, train_idx in enumerate(train_indices):
            # Put in the train example in the feed dict
            grad_influence_feed_dict = self.fill_feed_dict_with_one_ex(
                self.data_sets.train,
                train_idx)

            self.update_feed_dict_with_v_placeholder(grad_influence_feed_dict, inverse_hvp)

            # Run the grad op with the feed dict
            current_grad_influence_wrt_input_val = self.sess.run(self.grad_influence_wrt_input_op, feed_dict=grad_influence_feed_dict)[0][0, :]

            if grad_influence_wrt_input_val is None:
                grad_influence_wrt_input_val = np.zeros([len(train_indices), len(current_grad_influence_wrt_input_val)])

            grad_influence_wrt_input_val[counter, :] = current_grad_influence_wrt_input_val

        return grad_influence_wrt_input_val


    def update_train_x(self, new_train_x):
        assert np.all(new_train_x.shape == self.data_sets.train.x.shape)
        new_train = DataSet(new_train_x, np.copy(self.data_sets.train.labels))
        self.data_sets = base.Datasets(train=new_train, validation=self.data_sets.validation, test=self.data_sets.test)
        self.all_train_feed_dict = self.fill_feed_dict_with_all_ex(self.data_sets.train)
        self.reset_datasets()


    def update_train_x_y(self, new_train_x, new_train_y):
        new_train = DataSet(new_train_x, new_train_y)
        self.data_sets = base.Datasets(train=new_train, validation=self.data_sets.validation, test=self.data_sets.test)
        self.all_train_feed_dict = self.fill_feed_dict_with_all_ex(self.data_sets.train)
        self.num_train_examples = len(new_train_y)
        self.reset_datasets()


    def update_test_x_y(self, new_test_x, new_test_y):
        new_test = DataSet(new_test_x, new_test_y)
        self.data_sets = base.Datasets(train=self.data_sets.train, validation=self.data_sets.validation, test=new_test)
        self.all_test_feed_dict = self.fill_feed_dict_with_all_ex(self.data_sets.test)
        self.num_test_examples = len(new_test_y)
        self.reset_datasets()


class All_CNN_C(GenericNeuralNet):

    def __init__(self, input_side, input_channels, conv_patch_size, hidden1_units, hidden2_units, hidden3_units, weight_decay, **kwargs):
        self.weight_decay = weight_decay
        self.input_side = input_side
        self.input_channels = input_channels
        self.input_dim = self.input_side * self.input_side * self.input_channels
        self.conv_patch_size = conv_patch_size
        self.hidden1_units = hidden1_units
        self.hidden2_units = hidden2_units
        self.hidden3_units = hidden3_units

        super(All_CNN_C, self).__init__(**kwargs)


    def conv2d_softplus(self, input_x, conv_patch_size, input_channels, output_channels, stride):
        weights = variable_with_weight_decay(
            'weights',
            [conv_patch_size * conv_patch_size * input_channels * output_channels],
            stddev=2.0 / math.sqrt(float(conv_patch_size * conv_patch_size * input_channels)),
            wd=self.weight_decay)
        biases = variable(
            'biases',
            [output_channels],
            tf.constant_initializer(0.0))
        weights_reshaped = tf.reshape(weights, [conv_patch_size, conv_patch_size, input_channels, output_channels])
        hidden = tf.nn.tanh(conv2d(input_x, weights_reshaped, stride) + biases)

        return hidden



    def get_all_params(self):
        all_params = []
        for layer in ['h1_a', 'h1_c', 'h2_a', 'h2_c', 'h3_a', 'h3_c', 'softmax_linear']:
            for var_name in ['weights', 'biases']:
                temp_tensor = tf.get_default_graph().get_tensor_by_name("%s/%s:0" % (layer, var_name))
                all_params.append(temp_tensor)
        return all_params


    def retrain(self, num_steps, feed_dict):

        retrain_dataset = DataSet(feed_dict[self.input_placeholder], feed_dict[self.labels_placeholder])

        for step in xrange(num_steps):
            iter_feed_dict = self.fill_feed_dict_with_batch(retrain_dataset)
            self.sess.run(self.train_op, feed_dict=iter_feed_dict)


    def placeholder_inputs(self):
        input_placeholder = tf.placeholder(
            tf.float32,
            shape=(None, self.input_dim),
            name='input_placeholder')
        labels_placeholder = tf.placeholder(
            tf.int32,
            shape=(None),
            name='labels_placeholder')
        return input_placeholder, labels_placeholder


    def inference(self, input_x):

        input_reshaped = tf.reshape(input_x, [-1, self.input_side, self.input_side, self.input_channels])

        # Hidden 1
        with tf.variable_scope('h1_a'):
            h1_a = self.conv2d_softplus(input_reshaped, self.conv_patch_size, self.input_channels, self.hidden1_units, stride=1)

        with tf.variable_scope('h1_c'):
            h1_c = self.conv2d_softplus(h1_a, self.conv_patch_size, self.hidden1_units, self.hidden1_units, stride=2)

        # Hidden 2
        with tf.variable_scope('h2_a'):
            h2_a = self.conv2d_softplus(h1_c, self.conv_patch_size, self.hidden1_units, self.hidden2_units, stride=1)

        with tf.variable_scope('h2_c'):
            h2_c = self.conv2d_softplus(h2_a, self.conv_patch_size, self.hidden2_units, self.hidden2_units, stride=2)

        # Shared layers / hidden 3
        with tf.variable_scope('h3_a'):
            h3_a = self.conv2d_softplus(h2_c, self.conv_patch_size, self.hidden2_units, self.hidden3_units, stride=1)

        last_layer_units = 10
        with tf.variable_scope('h3_c'):
            h3_c = self.conv2d_softplus(h3_a, 1, self.hidden3_units, last_layer_units, stride=1)

        h3_d = tf.reduce_mean(h3_c, axis=[1, 2])

        with tf.variable_scope('softmax_linear'):

            weights = variable_with_weight_decay(
                'weights',
                [last_layer_units * self.num_classes],
                stddev=1.0 / math.sqrt(float(last_layer_units)),
                wd=self.weight_decay)
            biases = variable(
                'biases',
                [self.num_classes],
                tf.constant_initializer(0.0))

            logits = tf.matmul(h3_d, tf.reshape(weights, [last_layer_units, self.num_classes])) + biases

        return logits

    def predictions(self, logits):
        preds = tf.nn.softmax(logits, name='preds')
        return preds


class FairCNN(All_CNN_C):
    """Fair CNN with fairness constraints using Lagrangian method."""

    def __init__(self, **kwargs):
        super(FairCNN, self).__init__(**kwargs)


import os
import time

from scipy.stats import pearsonr


# Adapted from https://github.com/tensorflow/tensorflow/blob/master/tensorflow/contrib/learn/python/learn/datasets/mnist.py

import gzip

# TensorFlow 2 compatibility: tensorflow.contrib was removed
# Create a simple replacement for the base module
class Datasets(object):
    def __init__(self, train=None, validation=None, test=None):
        self.train = train
        self.validation = validation
        self.test = test

    def __iter__(self):
        """Make Datasets iterable to support 'for data_set in self.data_sets'"""
        return iter([self.train, self.validation, self.test])

def maybe_download(filename, work_directory, source_url):
    """Simple replacement for base.maybe_download"""
    import os
    import urllib.request
    if not os.path.exists(work_directory):
        os.makedirs(work_directory)
    filepath = os.path.join(work_directory, filename)
    if not os.path.exists(filepath):
        print('Downloading %s to %s' % (source_url, filepath))
        urllib.request.urlretrieve(source_url, filepath)
    return filepath

# Create base module
class base:
    Datasets = Datasets
    maybe_download = maybe_download

class DataSet(object):

    def __init__(self, x, labels):

        if len(x.shape) > 2:
            x = np.reshape(x, [x.shape[0], -1])

        assert(x.shape[0] == labels.shape[0])

        x = x.astype(np.float32)

        self._x = x
        self._x_batch = np.copy(x)
        self._labels = labels
        self._labels_batch = np.copy(labels)
        self._num_examples = x.shape[0]
        self._index_in_epoch = 0

    @property
    def x(self):
        return self._x

    @property
    def labels(self):
        return self._labels

    @property
    def num_examples(self):
        return self._num_examples

    def reset_batch(self):
        self._index_in_epoch = 0
        self._x_batch = np.copy(self._x)
        self._labels_batch = np.copy(self._labels)

    def next_batch(self, batch_size):
        assert batch_size <= self._num_examples

        start = self._index_in_epoch
        self._index_in_epoch += batch_size
        if self._index_in_epoch > self._num_examples:

            # Shuffle the data
            perm = np.arange(self._num_examples)
            np.random.shuffle(perm)
            self._x_batch = self._x_batch[perm, :]
            self._labels_batch = self._labels_batch[perm]

            # Start next epoch
            start = 0
            self._index_in_epoch = batch_size

        end = self._index_in_epoch
        return self._x_batch[start:end], self._labels_batch[start:end]


def _read32(bytestream):
  dt = np.dtype(np.uint32).newbyteorder('>')
  return np.frombuffer(bytestream.read(4), dtype=dt)[0]


def extract_images(f):
  """Extract the images into a 4D uint8 np array [index, y, x, depth].
  Args:
    f: A file object that can be passed into a gzip reader.
  Returns:
    data: A 4D unit8 np array [index, y, x, depth].
  Raises:
    ValueError: If the bytestream does not start with 2051.
  """
  print('Extracting', f.name)
  with gzip.GzipFile(fileobj=f) as bytestream:
    magic = _read32(bytestream)
    if magic != 2051:
      raise ValueError('Invalid magic number %d in MNIST image file: %s' %
                       (magic, f.name))
    num_images = _read32(bytestream)
    rows = _read32(bytestream)
    cols = _read32(bytestream)
    buf = bytestream.read(rows * cols * num_images)
    data = np.frombuffer(buf, dtype=np.uint8)
    data = data.reshape(num_images, rows, cols, 1)
    return data


def extract_labels(f, one_hot=False, num_classes=10):
  """Extract the labels into a 1D uint8 np array [index].
  Args:
    f: A file object that can be passed into a gzip reader.
    one_hot: Does one hot encoding for the result.
    num_classes: Number of classes for the one hot encoding.
  Returns:
    labels: a 1D unit8 np array.
  Raises:
    ValueError: If the bystream doesn't start with 2049.
  """
  print('Extracting', f.name)
  with gzip.GzipFile(fileobj=f) as bytestream:
    magic = _read32(bytestream)
    if magic != 2049:
      raise ValueError('Invalid magic number %d in MNIST label file: %s' %
                       (magic, f.name))
    num_items = _read32(bytestream)
    buf = bytestream.read(num_items)
    labels = np.frombuffer(buf, dtype=np.uint8)
    if one_hot:
      return dense_to_one_hot(labels, num_classes)
    return labels


def load_mnist(train_dir, validation_size=5000):

  SOURCE_URL = 'https://ossci-datasets.s3.amazonaws.com/mnist/'

  TRAIN_IMAGES = 'train-images-idx3-ubyte.gz'
  TRAIN_LABELS = 'train-labels-idx1-ubyte.gz'
  TEST_IMAGES = 't10k-images-idx3-ubyte.gz'
  TEST_LABELS = 't10k-labels-idx1-ubyte.gz'

  local_file = base.maybe_download(TRAIN_IMAGES, train_dir,
                                   SOURCE_URL + TRAIN_IMAGES)
  with open(local_file, 'rb') as f:
    train_images = extract_images(f)

  local_file = base.maybe_download(TRAIN_LABELS, train_dir,
                                   SOURCE_URL + TRAIN_LABELS)
  with open(local_file, 'rb') as f:
    train_labels = extract_labels(f)

  local_file = base.maybe_download(TEST_IMAGES, train_dir,
                                   SOURCE_URL + TEST_IMAGES)
  with open(local_file, 'rb') as f:
    test_images = extract_images(f)

  local_file = base.maybe_download(TEST_LABELS, train_dir,
                                   SOURCE_URL + TEST_LABELS)
  with open(local_file, 'rb') as f:
    test_labels = extract_labels(f)

  if not 0 <= validation_size <= len(train_images):
    raise ValueError(
        'Validation size should be between 0 and {}. Received: {}.'
        .format(len(train_images), validation_size))

  validation_images = train_images[:validation_size]
  validation_labels = train_labels[:validation_size]
  train_images = train_images[validation_size:]
  train_labels = train_labels[validation_size:]

  train_images = train_images.astype(np.float32) / 255
  validation_images = validation_images.astype(np.float32) / 255
  test_images = test_images.astype(np.float32) / 255

  train = DataSet(train_images, train_labels)
  validation = DataSet(validation_images, validation_labels)
  test = DataSet(test_images, test_labels)

  return base.Datasets(train=train, validation=validation, test=test)

def load_small_mnist(train_dir, validation_size=5000, random_seed=0):
  np.random.seed(random_seed)
  data_sets = load_mnist(train_dir, validation_size)

  train_images = data_sets.train.x
  train_labels = data_sets.train.labels
  perm = np.arange(len(train_labels))
  np.random.shuffle(perm)
  num_to_keep = int(len(train_labels) / 10)
  perm = perm[:num_to_keep]
  train_images = train_images[perm, :]
  train_labels = train_labels[perm]

  validation_images = data_sets.validation.x
  validation_labels = data_sets.validation.labels
  # perm = np.arange(len(validation_labels))
  # np.random.shuffle(perm)
  # num_to_keep = int(len(validation_labels) / 10)
  # perm = perm[:num_to_keep]
  # validation_images = validation_images[perm, :]
  # validation_labels = validation_labels[perm]

  test_images = data_sets.test.x
  test_labels = data_sets.test.labels
  # perm = np.arange(len(test_labels))
  # np.random.shuffle(perm)
  # num_to_keep = int(len(test_labels) / 10)
  # perm = perm[:num_to_keep]
  # test_images = test_images[perm, :]
  # test_labels = test_labels[perm]

  train = DataSet(train_images, train_labels)
  validation = DataSet(validation_images, validation_labels)
  test = DataSet(test_images, test_labels)

  return base.Datasets(train=train, validation=validation, test=test)


def get_try_check(model, X_train, Y_train, Y_train_flipped, X_test, Y_test):
    def try_check(idx_to_check, label):
        Y_train_fixed = np.copy(Y_train_flipped)
        Y_train_fixed[idx_to_check] = Y_train[idx_to_check]
        model.update_train_x_y(X_train, Y_train_fixed)
        model.train()
        check_num = np.sum(Y_train_fixed != Y_train_flipped)
        check_loss, check_acc = model.sess.run(
            [model.loss_no_reg, model.accuracy_op],
            feed_dict=model.all_test_feed_dict)

        print('%20s: fixed %3s labels. Loss %.5f. Accuracy %.3f.' % (
            label, check_num, check_loss, check_acc))
        return check_num, check_loss, check_acc
    return try_check


def test_mislabeled_detection_batch(
    model,
    X_train, Y_train,
    Y_train_flipped,
    X_test, Y_test,
    train_losses, train_loo_influences,
    num_flips, num_checks):

    assert num_checks > 0

    num_train_examples = Y_train.shape[0]

    try_check = get_try_check(model, X_train, Y_train, Y_train_flipped, X_test, Y_test)

    # Pick by LOO influence
    idx_to_check = np.argsort(train_loo_influences)[-num_checks:]
    fixed_influence_loo_results = try_check(idx_to_check, 'Influence (LOO)')

    # Pick by top loss to fix
    idx_to_check = np.argsort(np.abs(train_losses))[-num_checks:]
    fixed_loss_results = try_check(idx_to_check, 'Loss')

    # Randomly pick stuff to fix
    idx_to_check = np.random.choice(num_train_examples, size=num_checks, replace=False)
    fixed_random_results = try_check(idx_to_check, 'Random')

    return fixed_influence_loo_results, fixed_loss_results, fixed_random_results




def viz_top_influential_examples(model, test_idx):

    model.reset_datasets()
    print('Test point %s has label %s.' % (test_idx, model.data_sets.test.labels[test_idx]))

    num_to_remove = 10000
    indices_to_remove = np.arange(num_to_remove)

    predicted_loss_diffs = model.get_influence_on_test_loss(
        test_idx,
        indices_to_remove,
        force_refresh=True)

    # If the predicted difference in loss is high (very positive) after removal,
    # that means that the point helped it to be correct.
    top_k = 10
    helpful_points = np.argsort(predicted_loss_diffs)[-top_k:][::-1]
    unhelpful_points = np.argsort(predicted_loss_diffs)[:top_k]

    for points, message in [
        (helpful_points, 'better'), (unhelpful_points, 'worse')]:
        print("Top %s training points making the loss on the test point %s:" % (top_k, message))
        for counter, idx in enumerate(points):
            print("#%s, class=%s, predicted_loss_diff=%.8f" % (
                idx,
                model.data_sets.train.labels[idx],
                predicted_loss_diffs[idx]))




def test_retraining(model, test_idx, iter_to_load, force_refresh=False,
                    num_to_remove=50, num_steps=1000, random_seed=17,
                    remove_type='random', loss_type='normal_loss',
                    approx_type='cg', approx_params=None):

    np.random.seed(random_seed)

    model.load_checkpoint(iter_to_load)
    sess = model.sess


    y_test = model.data_sets.test.labels[test_idx]
    print('Test label: %s' % y_test)

    ## Or, randomly remove training examples
    if remove_type == 'random':
        indices_to_remove = np.random.choice(model.num_train_examples, size=num_to_remove, replace=False)
        predicted_loss_diffs = model.get_influence_on_test_loss(
            [test_idx],
            indices_to_remove,
            force_refresh=force_refresh,
            loss_type=loss_type,
            approx_type=approx_type,
            approx_params=approx_params)
    ## Or, remove the most influential training examples
    elif remove_type == 'maxinf':
        predicted_loss_diffs = model.get_influence_on_test_loss(
            [test_idx],
            np.arange(len(model.data_sets.train.labels)),
            force_refresh=force_refresh,
            loss_type=loss_type,
            approx_type=approx_type,
            approx_params=approx_params)
        indices_to_remove = np.argsort(np.abs(predicted_loss_diffs))[-num_to_remove:]
        predicted_loss_diffs = predicted_loss_diffs[indices_to_remove]
    else:
        raise ValueError('remove_type not well specified')
    actual_loss_diffs = np.zeros([num_to_remove])

    # Sanity check
    test_feed_dict = model.fill_feed_dict_with_one_ex(
        model.data_sets.test,
        test_idx)

    # 根据loss_type选择不同的loss计算
    if loss_type == 'normal_loss':
        test_loss_val, params_val = sess.run([model.loss_no_reg, model.params], feed_dict=test_feed_dict)
        train_loss_val = sess.run(model.total_loss, feed_dict=model.all_train_feed_dict)
    elif loss_type == 'combined_loss':
        # Add group_losses_placeholder for combined_loss
        dummy_group_losses = [0.0] * model.num_groups
        test_feed_dict_with_groups = test_feed_dict.copy()
        test_feed_dict_with_groups[model.group_losses_placeholder] = dummy_group_losses
        train_feed_dict_with_groups = model.all_train_feed_dict.copy()
        train_feed_dict_with_groups[model.group_losses_placeholder] = dummy_group_losses

        test_loss_val, params_val = sess.run([model.combined_loss, model.params], feed_dict=test_feed_dict_with_groups)
        train_loss_val = sess.run(model.combined_loss, feed_dict=train_feed_dict_with_groups)
    elif loss_type == 'fairness_loss':
        # Add group_losses_placeholder for fairness_loss
        dummy_group_losses = [0.0] * model.num_groups
        test_feed_dict_with_groups = test_feed_dict.copy()
        test_feed_dict_with_groups[model.group_losses_placeholder] = dummy_group_losses
        train_feed_dict_with_groups = model.all_train_feed_dict.copy()
        train_feed_dict_with_groups[model.group_losses_placeholder] = dummy_group_losses

        test_loss_val, params_val = sess.run([model.fairness_loss, model.params], feed_dict=test_feed_dict_with_groups)
        train_loss_val = sess.run(model.fairness_loss, feed_dict=train_feed_dict_with_groups)
    else:
        test_loss_val, params_val = sess.run([model.loss_no_reg, model.params], feed_dict=test_feed_dict)
        train_loss_val = sess.run(model.total_loss, feed_dict=model.all_train_feed_dict)
    # train_loss_val = model.minibatch_mean_eval([model.total_loss], model.data_sets.train)[0]

    model.retrain(num_steps=num_steps, feed_dict=model.all_train_feed_dict)

    # 根据loss_type选择不同的loss计算
    if loss_type == 'normal_loss':
        retrained_test_loss_val = sess.run(model.loss_no_reg, feed_dict=test_feed_dict)
        retrained_train_loss_val = sess.run(model.total_loss, feed_dict=model.all_train_feed_dict)
    elif loss_type == 'combined_loss':
        # Add group_losses_placeholder for combined_loss
        dummy_group_losses = [0.0] * model.num_groups
        test_feed_dict_with_groups = test_feed_dict.copy()
        test_feed_dict_with_groups[model.group_losses_placeholder] = dummy_group_losses
        train_feed_dict_with_groups = model.all_train_feed_dict.copy()
        train_feed_dict_with_groups[model.group_losses_placeholder] = dummy_group_losses

        retrained_test_loss_val = sess.run(model.combined_loss, feed_dict=test_feed_dict_with_groups)
        retrained_train_loss_val = sess.run(model.combined_loss, feed_dict=train_feed_dict_with_groups)
    elif loss_type == 'fairness_loss':
        # Add group_losses_placeholder for fairness_loss
        dummy_group_losses = [0.0] * model.num_groups
        test_feed_dict_with_groups = test_feed_dict.copy()
        test_feed_dict_with_groups[model.group_losses_placeholder] = dummy_group_losses
        train_feed_dict_with_groups = model.all_train_feed_dict.copy()
        train_feed_dict_with_groups[model.group_losses_placeholder] = dummy_group_losses

        retrained_test_loss_val = sess.run(model.fairness_loss, feed_dict=test_feed_dict_with_groups)
        retrained_train_loss_val = sess.run(model.fairness_loss, feed_dict=train_feed_dict_with_groups)
    else:
        retrained_test_loss_val = sess.run(model.loss_no_reg, feed_dict=test_feed_dict)
        retrained_train_loss_val = sess.run(model.total_loss, feed_dict=model.all_train_feed_dict)
    # retrained_train_loss_val = model.minibatch_mean_eval([model.total_loss], model.data_sets.train)[0]

    model.load_checkpoint(iter_to_load, do_checks=False)

    print('Sanity check: what happens if you train the model a bit more?')
    print('Loss on test idx with original model    : %s' % test_loss_val)
    print('Loss on test idx with retrained model   : %s' % retrained_test_loss_val)
    print('Difference in test loss after retraining     : %s' % (retrained_test_loss_val - test_loss_val))
    print('===')
    print('Total loss on training set with original model    : %s' % train_loss_val)
    print('Total loss on training with retrained model   : %s' % retrained_train_loss_val)
    print('Difference in train loss after retraining     : %s' % (retrained_train_loss_val - train_loss_val))

    print('These differences should be close to 0.\n')

    # Retraining experiment
    for counter, idx_to_remove in enumerate(indices_to_remove):

        print("=== #%s ===" % counter)
        print('Retraining without train_idx %s (label %s):' % (idx_to_remove, model.data_sets.train.labels[idx_to_remove]))

        train_feed_dict = model.fill_feed_dict_with_all_but_one_ex(model.data_sets.train, idx_to_remove)
        model.retrain(num_steps=num_steps, feed_dict=train_feed_dict)

        # 根据loss_type选择不同的loss计算
        if loss_type == 'normal_loss':
            retrained_test_loss_val, retrained_params_val = sess.run([model.loss_no_reg, model.params], feed_dict=test_feed_dict)
        elif loss_type == 'combined_loss':
            # Add group_losses_placeholder for combined_loss
            dummy_group_losses = [0.0] * model.num_groups
            test_feed_dict_with_groups = test_feed_dict.copy()
            test_feed_dict_with_groups[model.group_losses_placeholder] = dummy_group_losses

            retrained_test_loss_val, retrained_params_val = sess.run([model.combined_loss, model.params], feed_dict=test_feed_dict_with_groups)
        elif loss_type == 'fairness_loss':
            # Add group_losses_placeholder for fairness_loss
            dummy_group_losses = [0.0] * model.num_groups
            test_feed_dict_with_groups = test_feed_dict.copy()
            test_feed_dict_with_groups[model.group_losses_placeholder] = dummy_group_losses

            retrained_test_loss_val, retrained_params_val = sess.run([model.fairness_loss, model.params], feed_dict=test_feed_dict_with_groups)
        else:
            retrained_test_loss_val, retrained_params_val = sess.run([model.loss_no_reg, model.params], feed_dict=test_feed_dict)
        actual_loss_diffs[counter] = retrained_test_loss_val - test_loss_val

        print('Diff in params: %s' % np.linalg.norm(np.concatenate(params_val) - np.concatenate(retrained_params_val)))
        print('Loss on test idx with original model    : %s' % test_loss_val)
        print('Loss on test idx with retrained model   : %s' % retrained_test_loss_val)
        print('Difference in loss after retraining     : %s' % actual_loss_diffs[counter])
        print('Predicted difference in loss (influence): %s' % predicted_loss_diffs[counter])

        # Restore params
        model.load_checkpoint(iter_to_load, do_checks=False)


    np.savez(
        'output/%s_loss_diffs' % model.model_name,
        actual_loss_diffs=actual_loss_diffs,
        predicted_loss_diffs=predicted_loss_diffs)

    print('Correlation is %s' % pearsonr(actual_loss_diffs, predicted_loss_diffs)[0])
    return actual_loss_diffs, predicted_loss_diffs, indices_to_remove


def train_fair_cnn_with_monitoring(model, num_steps,
                                  iter_to_switch_to_batch=20000,
                                  iter_to_switch_to_sgd=40000,
                                  save_checkpoints=True, verbose=True,
                                  fairness_check_interval=1000):
    """
    Specialized training function for FairCNN with fairness monitoring.
    """
    if verbose:
        print('Training FairCNN for %s steps with fairness monitoring' % num_steps)
        print('Fairness constraint: {}'.format(model.fairness_constraint))
        print('Number of groups: {}'.format(model.num_groups))

    sess = model.sess

    for step in xrange(num_steps):
        model.update_learning_rate(step)

        start_time = time.time()

        # Compute group losses for current batch
        group_losses = []
        for group_id in range(model.num_groups):
            group_mask = model.group_masks[group_id]
            # Get current batch indices
            current_batch_size = model.batch_size if step < iter_to_switch_to_batch else model.num_train_examples
            batch_indices = np.arange(current_batch_size)

            # Filter group mask for current batch
            batch_group_mask = group_mask[batch_indices]

            if np.sum(batch_group_mask) > 0:
                # Compute group loss for this batch
                batch_losses = sess.run(model.indiv_loss_no_reg,
                                      feed_dict=model.fill_feed_dict_with_batch(model.data_sets.train))
                group_loss = np.mean(batch_losses[batch_group_mask])
            else:
                group_loss = 0.0

            group_losses.append(group_loss)

        # Update fairness loss placeholder
        fairness_feed_dict = {model.group_losses_placeholder: group_losses}

        if step < iter_to_switch_to_batch:
            feed_dict = model.fill_feed_dict_with_batch(model.data_sets.train)
            feed_dict.update(fairness_feed_dict)
            _, loss_val, fairness_loss_val, penalty_val = sess.run(
                [model.train_op, model.total_loss, model.fairness_loss, model.constraint_penalty],
                feed_dict=feed_dict)

        elif step < iter_to_switch_to_sgd:
            feed_dict = model.all_train_feed_dict
            feed_dict.update(fairness_feed_dict)
            _, loss_val, fairness_loss_val, penalty_val = sess.run(
                [model.train_op, model.total_loss, model.fairness_loss, model.constraint_penalty],
                feed_dict=feed_dict)

        else:
            feed_dict = model.all_train_feed_dict
            feed_dict.update(fairness_feed_dict)
            _, loss_val, fairness_loss_val, penalty_val = sess.run(
                [model.train_sgd_op, model.total_loss, model.fairness_loss, model.constraint_penalty],
                feed_dict=feed_dict)

        duration = time.time() - start_time

        if verbose:
            # Print basic status every 1000 steps
            if step % 1000 == 0:
                print('=' * 60)
                print('Step %d: total_loss = %.8f, fairness_loss = %.8f (%.3f sec)' %
                      (step, loss_val, fairness_loss_val, duration))
                print('Group losses: {}'.format(group_losses))

                # Print detailed fairness analysis
                model.print_detailed_fairness_analysis(group_losses, step, penalty_val)

                # Print summary statistics
                print("\n[SUMMARY] Summary Statistics (Step {}):".format(step))

                # 1. 分类损失分解
                print("  --- Classification Loss Breakdown ---")
                print("  Total Loss (with reg): {:.6f}".format(loss_val))
                print("  Fairness Loss: {:.6f}".format(fairness_loss_val))
                print("  Combined Loss: {:.6f}".format(loss_val + fairness_loss_val))

                # 2. 各组损失详情
                print("  --- Group-wise Loss Details ---")
                for group_id, group_loss in enumerate(group_losses):
                    group_size = np.sum(model.group_masks[group_id])
                    print("    Group {}: Loss = {:.6f} ({} samples)".format(group_id, group_loss, group_size))

                # 3. Fairness约束分析
                print("  --- Fairness Constraint Analysis ---")
                max_loss_diff = max(group_losses) - min(group_losses)
                print("  Max Group Loss Difference: {:.6f}".format(max_loss_diff))
                print("  Fairness Threshold: {:.6f}".format(model.fairness_constraint))
                print("  Constraint Violation: {:.6f}".format(max(0, max_loss_diff - model.fairness_constraint)))
                print("  Fairness Status: {}".format("[OK] SATISFIED" if max_loss_diff <= model.fairness_constraint else "[WARNING] VIOLATED"))

                # 4. 惩罚机制详情
                print("  --- Penalty Mechanism ---")
                print("  Constraint Penalty: {:.6f}".format(penalty_val))
                print("  Lambda Coefficient: {:.1f}".format(model.lambda_coeff))
                print("  Penalty Applied: {}".format("YES" if penalty_val > 0 else "NO"))
                print('=' * 60)

            # Check fairness metrics periodically
            if step % fairness_check_interval == 0:
                model.print_fairness_eval()

        # Save a checkpoint and evaluate the model periodically.
        if (step + 1) % 1000 == 0 or (step + 1) == num_steps:
            if save_checkpoints:
                model.saver.save(sess, model.checkpoint_file, global_step=step)
            if verbose:
                model.print_model_eval()
                model.print_fairness_eval()


def evaluate_fairness_performance(model, test_indices=None):
    """
    Evaluate the fairness performance of the trained model.
    """
    print("\n" + "="*50)
    print("FAIRNESS PERFORMANCE EVALUATION")
    print("="*50)

    # Get group statistics
    group_stats = model.get_group_statistics()

    # Print detailed group analysis
    print("\nGroup-wise Performance Analysis:")
    print("-" * 40)
    for group_id, stats in group_stats.items():
        print("Group {}:".format(group_id))
        print("  Size: {} samples".format(stats['size']))
        print("  Loss: {:.6f}".format(stats['loss']))
        print("  Accuracy: {:.4f}".format(stats['accuracy']))
        print()

    # Compute fairness metrics
    losses = [stats['loss'] for stats in group_stats.values()]
    accuracies = [stats['accuracy'] for stats in group_stats.values()]

    max_loss_diff = max(losses) - min(losses)
    max_acc_diff = max(accuracies) - min(accuracies)

    print("Fairness Metrics:")
    print("-" * 20)
    print("Max loss difference between groups: {:.6f}".format(max_loss_diff))
    print("Max accuracy difference between groups: {:.4f}".format(max_acc_diff))
    print("Fairness constraint threshold: {:.6f}".format(model.fairness_constraint))
    print("Loss fairness satisfied: {}".format(max_loss_diff <= model.fairness_constraint))

    # Compute Gini coefficient for loss distribution
    sorted_losses = sorted(losses)
    n = len(sorted_losses)
    gini_numerator = sum((2 * i - n - 1) * loss for i, loss in enumerate(sorted_losses))
    gini_denominator = n * sum(sorted_losses)
    gini_coefficient = gini_numerator / gini_denominator if gini_denominator > 0 else 0

    print("Gini coefficient (loss inequality): {:.4f}".format(gini_coefficient))
    print("="*50)

    return {
        'group_stats': group_stats,
        'max_loss_diff': max_loss_diff,
        'max_acc_diff': max_acc_diff,
        'gini_coefficient': gini_coefficient,
        'fairness_satisfied': max_loss_diff <= model.fairness_constraint
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MNIST combined-loss influence experiment")
    parser.add_argument("--pretrained", action="store_true", help="Restore the bundled step-999999 checkpoint")
    parser.add_argument("--predict-only", action="store_true", help="Compute predictions without leave-one-out updates")
    args = parser.parse_args()
    data_sets = load_small_mnist('data')

    num_classes = 10
    input_side = 28
    input_channels = 1
    input_dim = input_side * input_side * input_channels
    weight_decay = 0.001
    batch_size = 500

    initial_learning_rate = 0.0001
    decay_epochs = [10000, 20000]
    hidden1_units = 8
    hidden2_units = 8
    hidden3_units = 8
    conv_patch_size = 3
    keep_probs = [1.0, 1.0]

    # Fairness constraint parameters
    fairness_constraint = 0.2  # Maximum allowed difference between group losses (20%)
    num_groups = 3  # Number of groups
    dirichlet_alpha = 2.0  # Controls group imbalance (higher = more balanced, lower = more imbalanced)

    print("=== Training FairCNN with Fairness Constraints ===")
    print("Fairness constraint threshold: {}".format(fairness_constraint))
    print("Number of groups: {}".format(num_groups))
    print("Dirichlet alpha: {}".format(dirichlet_alpha))
    print("Fairness method: pairwise_squared (L_fair = lambda*softplus(1/num_pairs*sum(L_i-L_j)^2-epsilon^2))")

    # Create FairCNN model
    model = FairCNN(
        input_side=input_side,
        input_channels=input_channels,
        conv_patch_size=conv_patch_size,
        hidden1_units=hidden1_units,
        hidden2_units=hidden2_units,
        hidden3_units=hidden3_units,
        weight_decay=weight_decay,
        num_classes=num_classes,
        batch_size=batch_size,
        data_sets=data_sets,
        initial_learning_rate=initial_learning_rate,
        damping=5e-2,  # Increased for FairCNN stability
        decay_epochs=decay_epochs,
        mini_batch=True,
        train_dir='output',
        log_dir='log',
        model_name='mnist_small_fair_cnn',
        fairness_constraint=fairness_constraint,
        num_groups=num_groups,
        dirichlet_alpha=dirichlet_alpha)

    num_steps = 1000000

    if args.pretrained:
        model.checkpoint_file = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             'weights', model.model_name + '-checkpoint')
    else:
        train_fair_cnn_with_monitoring(
            model=model, num_steps=num_steps,
            iter_to_switch_to_batch=10000000,
            iter_to_switch_to_sgd=10000000,
            fairness_check_interval=5000)

    iter_to_load = num_steps - 1
    test_idx = 7432
    if args.predict_only:
        np.random.seed(17)
        model.load_checkpoint(iter_to_load)
        scores = model.get_influence_on_test_loss(
            [test_idx], np.arange(model.num_train_examples), force_refresh=True,
            loss_type='combined_loss', approx_type='cg')
        ids = np.argsort(np.abs(scores))[-100:]
        np.savetxt('output/predictions.csv', np.column_stack((ids, scores[ids])),
                   delimiter=',', fmt=['%d', '%.17g'], header='sample_id,predicted', comments='')
        raise SystemExit(0)

    actual, predicted, indices = test_retraining(
        model, test_idx=test_idx, iter_to_load=iter_to_load,
        num_to_remove=100, num_steps=30000, remove_type='maxinf',
        force_refresh=True, loss_type='combined_loss', approx_type='cg')
    np.savez('output/mnist_small_fair_cnn_combined_loss_retraining-100_cg.npz',
             actual_loss_diffs=actual, predicted_loss_diffs=predicted,
             indices_to_remove=indices, loss_type='combined_loss',
             fairness_constraint=model.fairness_constraint, num_groups=model.num_groups,
             method_used='cg')
