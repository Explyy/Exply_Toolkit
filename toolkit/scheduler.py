import torch
import math  # <--- Aggiunto per i calcoli del WSD
from typing import Optional
from diffusers.optimization import SchedulerType, TYPE_TO_SCHEDULER_FUNCTION, get_constant_schedule_with_warmup


def get_lr_scheduler(
        name: Optional[str],
        optimizer: torch.optim.Optimizer,
        **kwargs,
):
    if name == "cosine":
        if 'total_iters' in kwargs:
            kwargs['T_max'] = kwargs.pop('total_iters')
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, **kwargs
        )
    elif name == "cosine_with_restarts":
        if 'total_iters' in kwargs:
            kwargs['T_0'] = kwargs.pop('total_iters')
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, **kwargs
        )
    elif name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, **kwargs
        )
    elif name == "constant":
        if 'factor' not in kwargs:
            kwargs['factor'] = 1.0
        return torch.optim.lr_scheduler.ConstantLR(optimizer, **kwargs)
    elif name == "linear":
        return torch.optim.lr_scheduler.LinearLR(
            optimizer, **kwargs
        )
    # --- INIZIO AGGIUNTA WSD ---
    elif name == "wsd":
        # WSD: Warmup -> Stable -> Decay
        # Recupera i parametri dal config o usa i default
        num_warmup_steps = kwargs.get('num_warmup_steps', 0)
        total_steps = kwargs.get('total_iters', 1000)
        
        # Se num_decay_steps non è specificato nel yaml, usa il 25% finale degli step
        num_decay_steps = kwargs.get('num_decay_steps', int(total_steps * 0.25))
        
        # Calcola a che step iniziare il decay
        start_decay_step = total_steps - num_decay_steps

        def lr_lambda(current_step):
            # 1. Warmup: sale da 0 a 1
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            
            # 2. Stable: resta a 1 (pieno learning rate)
            if current_step < start_decay_step:
                return 1.0
            
            # 3. Decay: scende cosine fino a 0
            progress = float(current_step - start_decay_step) / float(max(1, num_decay_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    # --- FINE AGGIUNTA WSD ---

    elif name == 'constant_with_warmup':
        # see if num_warmup_steps is in kwargs
        if 'num_warmup_steps' not in kwargs:
            print(f"WARNING: num_warmup_steps not in kwargs. Using default value of 1000")
            kwargs['num_warmup_steps'] = 1000
        if 'total_iters' in kwargs:
            del kwargs['total_iters']
        return get_constant_schedule_with_warmup(optimizer, **kwargs)
    else:
        # try to use a diffusers scheduler
        print(f"Trying to use diffusers scheduler {name}")
        try:
            name = SchedulerType(name)
            schedule_func = TYPE_TO_SCHEDULER_FUNCTION[name]
            return schedule_func(optimizer, **kwargs)
        except Exception as e:
            print(e)
            pass
        raise ValueError(
            "Scheduler must be cosine, cosine_with_restarts, step, linear, constant or wsd"
        )