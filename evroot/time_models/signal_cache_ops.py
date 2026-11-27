"""Fuse sparse signal gathers without converting integer visibility identities."""
from functools import lru_cache
import os
import torch


def take_fields(fields,indices):
    return {key:None if value is None else value[indices] for key,value in fields.items()}


@lru_cache(maxsize=1)
def compiled_take_fields():
    return torch.compile(take_fields,fullgraph=True,dynamic=True,
        options={'triton.cudagraphs':False})


def signal_take(fields,indices,*,compiled=False):
    # Callers turn a Boolean mask into integer indices ONCE. Repeating Boolean
    # indexing for every field repeats nonzero extraction and device sync.
    if indices.dtype==torch.bool:indices=torch.where(indices)[0]
    flat={key:None if value is None else value.reshape(-1) for key,value in fields.items()}
    # A dynamo-guarded call costs more host time than eight eager gathers;
    # EVENTGS_EAGER_TAKE=1 keeps identical values with lower launch overhead.
    if os.environ.get('EVENTGS_EAGER_TAKE','0')=='1':compiled=False
    fn=compiled_take_fields() if compiled and indices.is_cuda else take_fields
    return fn(flat,indices)
