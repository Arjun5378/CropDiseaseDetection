import torch
from torch.optim.optimizer import Optimizer
import math

class NirmalOptimizerV2(Optimizer):
    def __init__(self, params, lr=0.001, beta=0.9, weight_decay=1e-4,
                 eps=1e-8, warmup_steps=1000, min_lr=1e-6):
        """
        NirmalOptimizer with warmup and adaptive features for deep learning
        
        Args:
            lr: Maximum learning rate
            beta: Momentum factor
            weight_decay: Weight decay (L2 regularization)
            eps: Numerical stability term
            warmup_steps: Number of warmup steps
            min_lr: Minimum learning rate
        """
        defaults = dict(lr=lr, beta=beta, weight_decay=weight_decay,
                       eps=eps, warmup_steps=warmup_steps, min_lr=min_lr)
        super(NirmalOptimizerV2, self).__init__(params, defaults)
        
        # Initialize step counter for each parameter
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['step'] = 0

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step with learning rate warmup"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta = group['beta']
            weight_decay = group['weight_decay']
            eps = group['eps']
            warmup_steps = group['warmup_steps']
            min_lr = group['min_lr']

            for p in group['params']:
                if p.grad is None:
                    continue
                    
                grad = p.grad
                state = self.state[p]
                state['step'] += 1
                current_step = state['step']

                # Learning rate warmup with linear scaling
                if current_step <= warmup_steps:
                    warmup_lr = lr * (current_step / warmup_steps)
                    current_lr = max(warmup_lr, min_lr)
                else:
                    current_lr = lr

                # Apply weight decay (L2 regularization)
                if weight_decay != 0:
                    grad = grad.add(p, alpha=weight_decay)

                # Initialize momentum buffer if needed
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(p)

                momentum_buffer = state['momentum_buffer']

                # Update momentum buffer: v_t = β * v_{t-1} + (1 - β) * g_t
                momentum_buffer.mul_(beta).add_(grad, alpha=1 - beta)

                # Parameter update: θ_t = θ_{t-1} - lr * v_t
                p.add_(momentum_buffer, alpha=-current_lr)

        return loss

    def get_current_lr(self):
        """Get current learning rate for the first parameter"""
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    state = self.state[p]
                    current_step = state.get('step', 0)
                    warmup_steps = group['warmup_steps']
                    lr = group['lr']
                    min_lr = group['min_lr']
                    
                    if current_step <= warmup_steps:
                        warmup_lr = lr * (current_step / warmup_steps)
                        return max(warmup_lr, min_lr)
                    else:
                        return lr
        return group['lr']

    def set_lr(self, new_lr):
        """Set new learning rate for all parameter groups"""
        for param_group in self.param_groups:
            param_group['lr'] = new_lr

    def get_step_count(self):
        """Get the current step count from the first parameter"""
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    state = self.state[p]
                    return state.get('step', 0)
        return 0

    def state_dict(self):
        """Returns the state of the optimizer as a dict"""
        # Save step counts and momentum buffers
        state_dict = super().state_dict()
        return state_dict

    def load_state_dict(self, state_dict):
        """Loads the optimizer state"""
        super().load_state_dict(state_dict)