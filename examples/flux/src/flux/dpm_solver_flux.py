"""
DPM-Solver++ for FLUX Diffusion Model

Adapted from the official DPM-Solver implementation:
https://github.com/LuChengTHU/dpm-solver

This module implements DPM-Solver++ specifically for FLUX, which is a fast
ODE solver that can generate high-quality samples in 10-20 steps.

Author: ICME 2026 Project
Date: 2025-11-19
"""

import torch
from torch import Tensor
from typing import Callable, Optional
import math


class NoiseScheduleVP:
    """
    Noise schedule for Variance Preserving (VP) diffusion models.
    Supports both discrete-time and continuous-time schedules.
    """
    def __init__(self, schedule='discrete', betas=None, alphas_cumprod=None,
                 continuous_beta_0=0.1, continuous_beta_1=20., dtype=torch.float32):
        """
        Initialize noise schedule.
        
        Args:
            schedule: 'discrete' or 'linear'
            betas: Beta array for discrete-time DPMs
            alphas_cumprod: Cumulative product of alphas for discrete-time DPMs
            continuous_beta_0: Starting beta for continuous-time DPMs
            continuous_beta_1: Ending beta for continuous-time DPMs
        """
        if schedule not in ['discrete', 'linear']:
            raise ValueError(f"Unsupported schedule: {schedule}")
        
        self.schedule = schedule
        if schedule == 'discrete':
            if betas is not None:
                log_alphas = 0.5 * torch.log(1 - betas).cumsum(dim=0)
            else:
                assert alphas_cumprod is not None
                log_alphas = 0.5 * torch.log(alphas_cumprod)
            self.T = 1.
            self.log_alpha_array = self.numerical_clip_alpha(log_alphas).reshape((1, -1,)).to(dtype=dtype)
            self.total_N = self.log_alpha_array.shape[1]
            self.t_array = torch.linspace(0., 1., self.total_N + 1)[1:].reshape((1, -1)).to(dtype=dtype)
        else:
            self.T = 1.
            self.total_N = 1000
            self.beta_0 = continuous_beta_0
            self.beta_1 = continuous_beta_1
    
    def numerical_clip_alpha(self, log_alphas, clipped_lambda=-5.1):
        """Clip log-SNR to ensure numerical stability."""
        log_sigmas = 0.5 * torch.log(1. - torch.exp(2. * log_alphas))
        lambs = log_alphas - log_sigmas  
        idx = torch.searchsorted(torch.flip(lambs, [0]), clipped_lambda)
        if idx > 0:
            log_alphas = log_alphas[:-idx]
        return log_alphas
    
    def marginal_log_mean_coeff(self, t):
        """Compute log(alpha_t)."""
        if self.schedule == 'discrete':
            return self._interpolate_fn(t.reshape((-1, 1)), self.t_array.to(t.device), 
                                       self.log_alpha_array.to(t.device)).reshape((-1))
        elif self.schedule == 'linear':
            return -0.25 * t ** 2 * (self.beta_1 - self.beta_0) - 0.5 * t * self.beta_0
    
    def marginal_alpha(self, t):
        """Compute alpha_t."""
        return torch.exp(self.marginal_log_mean_coeff(t))
    
    def marginal_std(self, t):
        """Compute sigma_t."""
        return torch.sqrt(1. - torch.exp(2. * self.marginal_log_mean_coeff(t)))
    
    def marginal_lambda(self, t):
        """Compute lambda_t = log(alpha_t) - log(sigma_t)."""
        log_mean_coeff = self.marginal_log_mean_coeff(t)
        log_std = 0.5 * torch.log(1. - torch.exp(2. * log_mean_coeff))
        return log_mean_coeff - log_std
    
    def inverse_lambda(self, lamb):
        """Compute t from lambda_t."""
        if self.schedule == 'linear':
            tmp = 2. * (self.beta_1 - self.beta_0) * torch.logaddexp(-2. * lamb, torch.zeros((1,)).to(lamb))
            Delta = self.beta_0**2 + tmp
            return tmp / (torch.sqrt(Delta) + self.beta_0) / (self.beta_1 - self.beta_0)
        elif self.schedule == 'discrete':
            log_alpha = -0.5 * torch.logaddexp(torch.zeros((1,)).to(lamb.device), -2. * lamb)
            t = self._interpolate_fn(log_alpha.reshape((-1, 1)), 
                                    torch.flip(self.log_alpha_array.to(lamb.device), [1]), 
                                    torch.flip(self.t_array.to(lamb.device), [1]))
            return t.reshape((-1,))
    
    def _interpolate_fn(self, x, xp, yp):
        """Piecewise linear interpolation."""
        N, K = x.shape[0], xp.shape[1]
        all_x = torch.cat([x.unsqueeze(2), xp.unsqueeze(0).repeat((N, 1, 1))], dim=2)
        sorted_all_x, x_indices = torch.sort(all_x, dim=2)
        x_idx = torch.argmin(x_indices, dim=2)
        cand_start_idx = x_idx - 1
        start_idx = torch.where(
            torch.eq(x_idx, 0),
            torch.tensor(1, device=x.device),
            torch.where(
                torch.eq(x_idx, K), torch.tensor(K - 2, device=x.device), cand_start_idx,
            ),
        )
        end_idx = torch.where(torch.eq(start_idx, cand_start_idx), start_idx + 2, start_idx + 1)
        start_x = torch.gather(sorted_all_x, dim=2, index=start_idx.unsqueeze(2)).squeeze(2)
        end_x = torch.gather(sorted_all_x, dim=2, index=end_idx.unsqueeze(2)).squeeze(2)
        start_idx2 = torch.where(
            torch.eq(x_idx, 0),
            torch.tensor(0, device=x.device),
            torch.where(
                torch.eq(x_idx, K), torch.tensor(K - 2, device=x.device), cand_start_idx,
            ),
        )
        y_positions_expanded = yp.unsqueeze(0).expand(N, -1, -1)
        start_y = torch.gather(y_positions_expanded, dim=2, index=start_idx2.unsqueeze(2)).squeeze(2)
        end_y = torch.gather(y_positions_expanded, dim=2, index=(start_idx2 + 1).unsqueeze(2)).squeeze(2)
        cand = start_y + (x - start_x) * (end_y - start_y) / (end_x - start_x)
        return cand


class DPMSolverPlusPlus:
    """
    DPM-Solver++ for FLUX diffusion model.
    
    This is a fast ODE solver that can generate high-quality samples in 10-20 steps.
    It uses exponential integrators and the semi-linear structure of diffusion ODEs.
    """
    
    def __init__(self, model_fn: Callable, noise_schedule: NoiseScheduleVP,
                 algorithm_type: str = "dpmsolver++"):
        """
        Initialize DPM-Solver++.
        
        Args:
            model_fn: Noise prediction model function (x, t) -> noise
            noise_schedule: NoiseScheduleVP object
            algorithm_type: "dpmsolver" or "dpmsolver++"
        """
        self.model = lambda x, t: model_fn(x, t.expand((x.shape[0])))
        self.noise_schedule = noise_schedule
        assert algorithm_type in ["dpmsolver", "dpmsolver++"]
        self.algorithm_type = algorithm_type
    
    def data_prediction_fn(self, x, t):
        """Convert noise prediction to data prediction."""
        noise = self.model(x, t)
        alpha_t = self.noise_schedule.marginal_alpha(t)
        sigma_t = self.noise_schedule.marginal_std(t)
        x0 = (x - sigma_t * noise) / alpha_t
        return x0
    
    def model_fn(self, x, t):
        """Get model output (noise or data prediction based on algorithm type)."""
        if self.algorithm_type == "dpmsolver++":
            return self.data_prediction_fn(x, t)
        else:
            return self.model(x, t)
    
    def get_time_steps(self, skip_type, t_T, t_0, N, device):
        """Compute intermediate time steps."""
        if skip_type == 'logSNR':
            lambda_T = self.noise_schedule.marginal_lambda(torch.tensor(t_T).to(device))
            lambda_0 = self.noise_schedule.marginal_lambda(torch.tensor(t_0).to(device))
            logSNR_steps = torch.linspace(lambda_T.cpu().item(), lambda_0.cpu().item(), N + 1).to(device)
            return self.noise_schedule.inverse_lambda(logSNR_steps)
        elif skip_type == 'time_uniform':
            return torch.linspace(t_T, t_0, N + 1).to(device)
        elif skip_type == 'time_quadratic':
            t_order = 2
            t = torch.linspace(t_T**(1. / t_order), t_0**(1. / t_order), N + 1).pow(t_order).to(device)
            return t
        else:
            raise ValueError(f"Unsupported skip_type: {skip_type}")
    
    def dpm_solver_first_update(self, x, s, t, model_s=None):
        """DPM-Solver-1 (equivalent to DDIM)."""
        ns = self.noise_schedule
        lambda_s, lambda_t = ns.marginal_lambda(s), ns.marginal_lambda(t)
        h = lambda_t - lambda_s
        log_alpha_s, log_alpha_t = ns.marginal_log_mean_coeff(s), ns.marginal_log_mean_coeff(t)
        sigma_s, sigma_t = ns.marginal_std(s), ns.marginal_std(t)
        alpha_t = torch.exp(log_alpha_t)

        if self.algorithm_type == "dpmsolver++":
            phi_1 = torch.expm1(-h)
            if model_s is None:
                model_s = self.model_fn(x, s)
            x_t = (sigma_t / sigma_s * x - alpha_t * phi_1 * model_s)
            return x_t, model_s
        else:
            phi_1 = torch.expm1(h)
            if model_s is None:
                model_s = self.model_fn(x, s)
            x_t = (torch.exp(log_alpha_t - log_alpha_s) * x - (sigma_t * phi_1) * model_s)
            return x_t, model_s

    def singlestep_dpm_solver_second_update(self, x, s, t, r1=0.5, model_s=None):
        """DPM-Solver-2 (second-order)."""
        ns = self.noise_schedule
        lambda_s, lambda_t = ns.marginal_lambda(s), ns.marginal_lambda(t)
        h = lambda_t - lambda_s
        lambda_s1 = lambda_s + r1 * h
        s1 = ns.inverse_lambda(lambda_s1)
        log_alpha_s, log_alpha_s1, log_alpha_t = ns.marginal_log_mean_coeff(s), ns.marginal_log_mean_coeff(s1), ns.marginal_log_mean_coeff(t)
        sigma_s, sigma_s1, sigma_t = ns.marginal_std(s), ns.marginal_std(s1), ns.marginal_std(t)
        alpha_s1, alpha_t = torch.exp(log_alpha_s1), torch.exp(log_alpha_t)

        if self.algorithm_type == "dpmsolver++":
            phi_11 = torch.expm1(-r1 * h)
            phi_1 = torch.expm1(-h)

            if model_s is None:
                model_s = self.model_fn(x, s)
            x_s1 = (sigma_s1 / sigma_s) * x - (alpha_s1 * phi_11) * model_s
            model_s1 = self.model_fn(x_s1, s1)
            x_t = (
                (sigma_t / sigma_s) * x
                - (alpha_t * phi_1) * model_s
                + (alpha_t / r1 * (phi_1 / h + 1.)) * (model_s1 - model_s)
            )
            return x_t, model_s, model_s1
        else:
            phi_11 = torch.expm1(r1 * h)
            phi_1 = torch.expm1(h)

            if model_s is None:
                model_s = self.model_fn(x, s)
            x_s1 = (torch.exp(log_alpha_s1 - log_alpha_s)) * x - (sigma_s1 * phi_11) * model_s
            model_s1 = self.model_fn(x_s1, s1)
            x_t = (
                (torch.exp(log_alpha_t - log_alpha_s)) * x
                - (sigma_t * phi_1) * model_s
                - (sigma_t / r1 * (phi_1 / h - 1.)) * (model_s1 - model_s)
            )
            return x_t, model_s, model_s1

    def dpm_solver_adaptive(self, x, order, t_T, t_0, h_init=0.05, atol=0.0078, rtol=0.05,
                           theta=0.9, t_err=1e-5):
        """
        Adaptive step size DPM-Solver.

        Args:
            x: Initial value at time t_T
            order: Solver order (2 or 3)
            t_T: Starting time
            t_0: Ending time
            h_init: Initial step size
            atol: Absolute tolerance
            rtol: Relative tolerance
            theta: Safety factor for step size adjustment
            t_err: Time tolerance

        Returns:
            x_0: Solution at time t_0
            nfe: Number of function evaluations
        """
        ns = self.noise_schedule
        s = t_T * torch.ones((1,)).to(x)
        lambda_s = ns.marginal_lambda(s)
        lambda_0 = ns.marginal_lambda(t_0 * torch.ones_like(s).to(x))
        h = h_init * torch.ones_like(s).to(x)
        x_prev = x
        nfe = 0

        if order == 2:
            r1 = 0.5
            lower_update = lambda x, s, t: self.dpm_solver_first_update(x, s, t)
            higher_update = lambda x, s, t, model_s: self.singlestep_dpm_solver_second_update(x, s, t, r1=r1, model_s=model_s)
        else:
            raise ValueError(f"For adaptive solver, order must be 2, got {order}")

        step_count = 0
        while torch.abs((s - t_0)).mean() > t_err:
            t = ns.inverse_lambda(lambda_s + h)
            x_lower, model_s = lower_update(x, s, t)
            x_higher, _, _ = higher_update(x, s, t, model_s)

            delta = torch.max(torch.ones_like(x).to(x) * atol, rtol * torch.max(torch.abs(x_lower), torch.abs(x_prev)))
            norm_fn = lambda v: torch.sqrt(torch.square(v.reshape((v.shape[0], -1))).mean(dim=-1, keepdim=True))
            E = norm_fn((x_higher - x_lower) / delta).max()

            if torch.all(E <= 1.):
                x = x_higher
                s = t
                x_prev = x_lower
                lambda_s = ns.marginal_lambda(s)
                step_count += 1

            h = torch.min(theta * h * torch.float_power(E, -1. / order).float(), lambda_0 - lambda_s)
            nfe += order

        return x, nfe

