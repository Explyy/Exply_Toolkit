import torch

# Tenta di importare bitsandbytes, se fallisce gestisce l'errore gracefully
try:
    import bitsandbytes
except ImportError:
    bitsandbytes = None

def get_optimizer(params, optimizer_type, learning_rate, optimizer_params=None):
    if optimizer_params is None:
        optimizer_params = {}

    # Normalizza il nome in minuscolo per evitare errori di battitura
    optimizer_type = optimizer_type.lower()

    # --- OTTIMIZZATORI STANDARD (TORCH) ---
    if optimizer_type == 'adam':
        return torch.optim.Adam(params, lr=learning_rate, **optimizer_params)

    elif optimizer_type == 'adamw':
        return torch.optim.AdamW(params, lr=learning_rate, **optimizer_params)

    elif optimizer_type == 'sgd':
        return torch.optim.SGD(params, lr=learning_rate, **optimizer_params)

    # --- OTTIMIZZATORI 8-BIT (BITSANDBYTES) ---
    elif optimizer_type == 'adamw8bit':
        if bitsandbytes is None:
            raise ImportError("bitsandbytes is not installed. Please install it to use 8-bit optimizers.")
        return bitsandbytes.optim.AdamW8bit(params, lr=learning_rate, **optimizer_params)

    elif optimizer_type == 'lion8bit':
        if bitsandbytes is None:
            raise ImportError("bitsandbytes is not installed.")
        return bitsandbytes.optim.Lion8bit(params, lr=learning_rate, **optimizer_params)
    
    elif optimizer_type == 'ademamix8bit':
        if bitsandbytes is None:
            raise ImportError("bitsandbytes is not installed.")
        # Nota: ademamix8bit non supporta parametri avanzati come grokking/beta_decay
        return bitsandbytes.optim.AdEMAMix8bit(params, lr=learning_rate, **optimizer_params)

    # --- OTTIMIZZATORI SPECIALI ---
    elif optimizer_type == 'prodigy':
        try:
            import prodigyopt
        except ImportError:
            raise ImportError("prodigyopt is not installed. Run 'pip install prodigyopt'")
        return prodigyopt.Prodigy(params, lr=learning_rate, **optimizer_params)

    elif optimizer_type.startswith('dadapt'):
        try:
            import dadaptation
        except ImportError:
            raise ImportError("dadaptation is not installed. Run 'pip install dadaptation'")
        
        if optimizer_type == 'dadaptadam':
            return dadaptation.DAdaptAdam(params, lr=learning_rate, **optimizer_params)
        elif optimizer_type == 'dadaptlion':
            return dadaptation.DAdaptLion(params, lr=learning_rate, **optimizer_params)
        else:
            # Fallback generico per altri dadapt
            return dadaptation.DAdaptAdam(params, lr=learning_rate, **optimizer_params)

    # --- MODIFICA AGGIUNTA PER TE: ADEMAMIX FULL (PYTORCH-OPTIMIZER) ---
    elif optimizer_type == 'ademamix':
        try:
            import pytorch_optimizer
        except ImportError:
            raise ImportError("pytorch-optimizer is not installed. Run 'pip install pytorch-optimizer'")
        
        # Questo è quello che supporta Grokking, Decouple e parametri avanzati
        return pytorch_optimizer.AdEMAMix(params, lr=learning_rate, **optimizer_params)

    # --- GESTIONE ERRORI ---
    else:
        raise ValueError(f"Unknown optimizer type {optimizer_type}")