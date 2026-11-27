from evroot.evaluation.provenance import content_fingerprint


def test_top_level_built_cuda_binary_is_part_of_content_signature(tmp_path):
    binary=tmp_path/'eventgs_cuda_tangent.cpython-310-x86_64-linux-gnu.so'
    binary.write_bytes(b'compiled state a');before=content_fingerprint(tmp_path)
    binary.write_bytes(b'compiled state b');after=content_fingerprint(tmp_path)
    assert before!=after
