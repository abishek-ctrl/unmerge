import json
import shutil
import struct
import zlib

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

import unmerge
from unmerge.checkpoint import TensorFile
from unmerge.cli import main


def tiny(seed=0, vocab=300):
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False,
    )  # fmt: skip
    return LlamaForCausalLM(cfg).to(torch.bfloat16)


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    """A base, and the same model after a real PEFT merge."""
    from peft import LoraConfig, get_peft_model

    root = tmp_path_factory.mktemp("models")
    model = tiny()
    model.save_pretrained(root / "base")
    peft = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"])
    )
    torch.manual_seed(1)
    truth = {}
    for name, m in peft.named_modules():
        if hasattr(m, "lora_B") and "default" in getattr(m, "lora_B", {}):
            torch.nn.init.normal_(m.lora_A["default"].weight, std=0.05)
            torch.nn.init.normal_(m.lora_B["default"].weight, std=0.01)
            truth[name.removeprefix("base_model.model.")] = m.get_delta_weight("default").float()
    peft.merge_and_unload().save_pretrained(root / "tuned")
    (root / "tuned" / "tokenizer.json").write_text('{"a": 1}')
    (root / "tuned" / "LICENSE").write_text("MIT")
    return root, truth


def test_whole_model_byte_for_byte(folders, tmp_path):
    root, _ = folders
    index = unmerge.pack(root / "base", root / "tuned", tmp_path / "m.unmerge")
    assert unmerge.summary(index)["modes"]["lowrank"]["tensors"] == 6
    files = unmerge.unpack(tmp_path / "m.unmerge", root / "base", tmp_path / "back")
    assert {f.name for f in files} == {p.name for p in (root / "tuned").iterdir()}
    for f in files:
        assert f.read_bytes() == (root / "tuned" / f.name).read_bytes()
    assert unmerge.read_index(tmp_path / "m.unmerge") == json.loads(json.dumps(index))


def test_what_is_left_out_is_named(folders, tmp_path, capsys):
    root, _ = folders
    shutil.copytree(root / "tuned", tmp_path / "m")
    (tmp_path / "m" / "onnx").mkdir()
    assert main(["pack", str(root / "base"), str(tmp_path / "m"), "-o", str(tmp_path / "x")]) == 0
    assert "left out: onnx" in capsys.readouterr().out


def test_wrong_base_and_damage_are_noticed(folders, tmp_path):
    root, _ = folders
    out = tmp_path / "m.unmerge"
    unmerge.pack(root / "base", root / "tuned", out)
    tiny(seed=5).save_pretrained(tmp_path / "other")
    with pytest.raises(unmerge.WrongBase):
        unmerge.unpack(out, tmp_path / "other", tmp_path / "back")
    data = bytearray(out.read_bytes())
    rows = unmerge.read_index(out)["files"][-1]["tensors"]
    a, n = next(r["at"] for r in rows if r["mode"] == "lowrank")
    data[a + n // 2] ^= 1
    (tmp_path / "bad").write_bytes(data)
    with pytest.raises(ValueError, match="damaged"):
        unmerge.unpack(tmp_path / "bad", root / "base", tmp_path / "back2")
    assert not list((tmp_path / "back2").glob("model.safetensors*"))
    (tmp_path / "short").write_bytes(data[:-5])
    with pytest.raises(ValueError):
        unmerge.read_index(tmp_path / "short")


def test_resized_vocabulary_new_tensors_and_integers(folders, tmp_path):
    root, _ = folders
    t = load_file(root / "tuned" / "model.safetensors")
    emb = t["model.embed_tokens.weight"]
    t["model.embed_tokens.weight"] = torch.cat([emb, torch.randn(8, emb.shape[1]).to(emb.dtype)])
    t["lm_head.weight"] = t["lm_head.weight"][:200].clone()
    t["score.weight"] = torch.randn(3, 128)
    t["steps"] = torch.arange(10)
    (tmp_path / "m").mkdir()
    save_file(t, tmp_path / "m" / "model.safetensors")
    index = unmerge.pack(root / "base", tmp_path / "m", tmp_path / "m.unmerge")
    modes = {r["name"]: r["mode"] for r in index["files"][0]["tensors"]}
    assert modes["score.weight"] == "new" and modes["steps"] == "plain"
    assert modes["lm_head.weight"] == "same"
    back = unmerge.unpack(tmp_path / "m.unmerge", root / "base", tmp_path / "back")[0]
    assert back.read_bytes() == (tmp_path / "m" / "model.safetensors").read_bytes()


def test_adapter_is_the_one_that_was_merged(folders, tmp_path):
    from peft import PeftModel

    root, truth = folders
    unmerge.pack(root / "base", root / "tuned", tmp_path / "m.unmerge")
    info = unmerge.export(tmp_path / "m.unmerge", tmp_path / "adapter")
    assert info == {"modules": 6, "ranks": [4], "left_out": []}
    base = LlamaForCausalLM.from_pretrained(root / "base", dtype=torch.float32)
    peft = PeftModel.from_pretrained(base, tmp_path / "adapter")
    for name, want in truth.items():
        got = peft.base_model.model.get_submodule(name).get_delta_weight("default")
        assert (got - want).abs().mean() < 0.05 * want.abs().mean()


def test_command_line(folders, tmp_path, capsys):
    root, _ = folders
    out = str(tmp_path / "m.unmerge")
    assert main(["pack", str(root / "base"), str(root / "tuned"), "-o", out]) == 0
    assert "low-rank change" in capsys.readouterr().out
    assert main(["show", out]) == 0
    assert main(["unpack", out, str(root / "base"), "-o", str(tmp_path / "back")]) == 0
    assert "verified" in capsys.readouterr().out
    assert main(["adapter", out, "-o", str(tmp_path / "ad")]) == 0
    assert main(["show", str(root / "tuned" / "config.json")]) == 1


def test_unpacking_needs_no_torch(folders, tmp_path):
    import subprocess
    import sys

    root, _ = folders
    unmerge.pack(root / "base", root / "tuned", tmp_path / "m.unmerge")
    code = "import sys; sys.modules['torch'] = None; import unmerge; unmerge.unpack(*sys.argv[1:])"
    paths = [str(p) for p in (tmp_path / "m.unmerge", root / "base", tmp_path / "b")]
    subprocess.run([sys.executable, "-c", code, *paths], check=True)
    assert np.array_equal(
        np.fromfile(tmp_path / "b" / "model.safetensors", np.uint8),
        np.fromfile(root / "tuned" / "model.safetensors", np.uint8),
    )


def test_a_hostile_name_stays_inside_the_folder(folders, tmp_path):
    root, _ = folders
    unmerge.pack(root / "base", root / "tuned", tmp_path / "m.unmerge")
    index = unmerge.read_index(tmp_path / "m.unmerge")
    for spec in index["files"]:
        spec["name"] = "../../" + spec["name"]
    data = (tmp_path / "m.unmerge").read_bytes()
    old = struct.unpack("<Q", data[-16:-8])[0]
    head = zlib.compress(json.dumps(index).encode())
    tail = head + struct.pack("<Q", len(head)) + b"UNMERGE1"
    (tmp_path / "evil").write_bytes(data[: -16 - old] + tail)
    out = tmp_path / "a" / "b" / "c"
    files = unmerge.unpack(tmp_path / "evil", root / "base", out)
    assert files and all(f.resolve().parent == out.resolve() for f in files)


def test_tied_head_written_out_costs_nothing(folders, tmp_path):
    t = load_file(folders[0] / "base" / "model.safetensors")
    del t["lm_head.weight"]
    save_file(t, tmp_path / "base.safetensors")
    save_file(
        t | {"lm_head.weight": t["model.embed_tokens.weight"].clone()}, tmp_path / "new.safetensors"
    )
    index = unmerge.pack(
        tmp_path / "base.safetensors", tmp_path / "new.safetensors", tmp_path / "x"
    )
    row = next(r for r in index["files"][0]["tensors"] if r["name"] == "lm_head.weight")
    assert row["mode"] == "same" and row["base"] == "model.embed_tokens.weight"


def test_bytes_that_no_tensor_owns_are_refused(tmp_path):
    for spans, size in (([[0, 4], [8, 12]], 12), ([[0, 4], [4, 8]], 9)):
        spec = {
            f"t{i}": {"dtype": "F32", "shape": [1], "data_offsets": s} for i, s in enumerate(spans)
        }
        head = json.dumps(spec).encode()
        (tmp_path / "x").write_bytes(struct.pack("<Q", len(head)) + head + bytes(size))
        with pytest.raises(ValueError):
            TensorFile(tmp_path / "x")


def test_adapter_with_mixed_ranks(folders, tmp_path):
    from peft import PeftModel

    root, _ = folders
    t = load_file(root / "base" / "model.safetensors")
    gen = torch.Generator().manual_seed(0)
    truth = {}
    for i, rank in ((0, 2), (1, 5)):
        for part in ("gate_proj", "up_proj")[: 2 - i]:
            name = f"model.layers.{i}.mlp.{part}"
            truth[name] = (
                1e-3 * torch.randn(256, rank, generator=gen) @ torch.randn(rank, 128, generator=gen)
            )
            t[name + ".weight"] = (t[name + ".weight"].float() + truth[name]).bfloat16()
    save_file(t, tmp_path / "new.safetensors", {"format": "pt"})
    unmerge.pack(root / "base", tmp_path / "new.safetensors", tmp_path / "x")
    assert unmerge.export(tmp_path / "x", tmp_path / "ad")["ranks"] == [2, 5]
    base = LlamaForCausalLM.from_pretrained(root / "base", dtype=torch.float32)
    peft = PeftModel.from_pretrained(base, tmp_path / "ad")
    for name, want in truth.items():
        got = peft.base_model.model.get_submodule(name).get_delta_weight("default")
        assert (got - want).abs().mean() < 0.1 * want.abs().mean()
