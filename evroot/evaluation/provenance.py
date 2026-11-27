"""Portable fingerprints for numerical experiments, including uncommitted code."""
from __future__ import annotations
import hashlib
from pathlib import Path


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def configure_renderer(method_config):
    """Freeze a shared numerical signal for the direct method AND RGB baselines."""
    import os
    settings = method_config.get('renderer_backend', {})
    precision = settings.get('projection_precision', 'stock')
    if precision not in {'stock', 'mixed', 'float64'}:
        raise ValueError(f'Invalid projection_precision: {precision}')
    os.environ['EVENTGS_RENDER_PRECISION'] = precision
    implementation=settings.get('projection_implementation','matmul')
    if implementation not in {'matmul','elementwise'}:
        raise ValueError(f'Invalid projection_implementation: {implementation}')
    os.environ['EVENTGS_PROJECTION_IMPL']=implementation
    os.environ['EVENTGS_SWEPT_CANDIDATES']='1' if settings.get('conservative_sparse_candidates',False) else '0'
    os.environ['EVENTGS_SPARSE_TILE_INDEX']='1' if settings.get('sparse_tile_index',False) else '0'
    os.environ['EVENTGS_RESIDENT_ACTORS']='1' if settings.get('resident_actors',False) else '0'
    os.environ['EVENTGS_RIGID_CANDIDATES']='1' if settings.get('rigid_candidate_bounds',False) else '0'
    os.environ['EVENTGS_FILTER_LARGE_CANDIDATES']='1' if settings.get('filter_large_candidates',False) else '0'
    os.environ['EVENTGS_FUSED_PROJECT']='1' if settings.get('fused_projection',False) else '0'
    os.environ['EVENTGS_ACTIVE_DEPTH_SORT']='1' if settings.get('active_depth_sort',False) else '0'
    os.environ['EVENTGS_ASYNC_TRANSFERS']='1' if settings.get('async_transfers',False) else '0'
    os.environ['EVENTGS_GPU_INTERVAL_CONTROL']='1' if settings.get('fused_interval_control',False) else '0'
    os.environ['EVENTGS_DEFER_PRUNED_POTENTIAL']='1' if settings.get('defer_pruned_potential',False) else '0'
    pose_backend=settings.get('cpu_pose_backend','torch')
    if pose_backend not in {'torch','numpy'}:raise ValueError('Invalid CPU pose backend')
    os.environ['EVENTGS_CPU_POSE_BACKEND']=pose_backend
    for setting,variable,default,choices in (
            ('query_cache','EVENTGS_QUERY_CACHE','legacy',{'legacy','compact'}),
            ('tile_offsets','EVENTGS_INDEX_OFFSETS','bincount',{'bincount','searchsorted'}),
            ('controller_indices','EVENTGS_CONTROLLER_INDEX','legacy',{'legacy','compact'})):
        value=settings.get(setting,default)
        if value not in choices:raise ValueError(f'Invalid {setting}: {value}')
        os.environ[variable]=value
    scene_device=settings.get('scene_device','cpu')
    if scene_device not in {'cpu','cuda'}:raise ValueError('scene_device must be cpu or cuda')
    os.environ['EVENTGS_SCENE_DEVICE']=scene_device
    os.environ['EVENTGS_COMPILE_PROJECTION'] = '1' if settings.get('compile_projection', False) else '0'
    policy=settings.get('support_policy','stock')
    if policy not in {'stock','smooth'}:raise ValueError(f'Invalid support_policy {policy}')
    os.environ['EVENTGS_SUPPORT_POLICY']=policy
    os.environ['EVENTGS_ALPHA_EPS']=str(settings.get('alpha_epsilon',1e-5))
    os.environ['EVENTGS_TRANSMITTANCE_POLICY']=str(settings.get('transmittance_policy','stock'))
    os.environ['EVENTGS_TRANSMITTANCE_EPS']=str(settings.get('transmittance_epsilon',1e-5))
    from evroot.renderer.transmittance import transmittance_settings
    transmittance_settings()  # Fail before rendering or accepting a partial run.


def content_fingerprint(root: Path, files=()) -> str:
    digest = hashlib.sha256()
    sources = sorted(p for folder in ("evroot", "scripts") for p in (root/folder).rglob("*")
                     if p.suffix in {".py", ".cu", ".cpp", ".cuh", ".sh"})
    external_sources=('DVS-Voltmeter','v2e/v2ecore','V2CE-Toolbox/scripts',
        'rpg_vid2e/esim_torch','downstream/TESPEC','downstream/rpg_e2vid')
    for folder in external_sources:
        sources+=sorted(p for p in (root/'third_party'/folder).rglob('*')
            if p.suffix in {'.py','.cu','.cpp','.cuh','.h'} and 'build' not in p.parts)
    sources += [p for p in (root/'third_party/v2e/v2e.py',root/'third_party/V2CE-Toolbox/v2ce.py') if p.is_file()]
    sources += sorted((root/'evroot/renderer/cuda').glob('*.so'))
    # setup.py build_ext --inplace places this top-level extension at ROOT,
    # which is also the first import location used by the renderer loader.
    sources += sorted(root.glob('eventgs_cuda_tangent*.so'))
    for path in sorted(set(sources+list(files))):
        try:
            name = str(path.resolve().relative_to(root.resolve()))
        except ValueError:
            name = path.name
        digest.update(name.encode()+b"\0")
        with path.open("rb") as source:
            for block in iter(lambda: source.read(8*1024*1024), b""):
                digest.update(block)
    return digest.hexdigest()
