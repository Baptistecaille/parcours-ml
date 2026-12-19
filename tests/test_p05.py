import torch

from parcours.datasets.animaux import augment, fingerprints, load_pets


def test_no_image_in_both_train_and_test():
    tr, te = fingerprints()
    assert not tr & te and len(tr) > 3000 and len(te) > 3000


def test_pets_shapes_and_37_breeds():
    Xtr, ytr, Xte, yte, noms = load_pets(size=32)
    assert Xtr.shape[1:] == (32, 32, 3) and Xtr.dtype.name == "uint8"
    assert len(set(ytr.tolist())) == len(set(yte.tolist())) == len(noms) == 37


def test_augment_changes_images_keeps_shape_and_input_untouched():
    x = torch.rand(16, 3, 32, 32)
    before = x.clone()
    y = augment(x, torch.Generator().manual_seed(0))
    assert y.shape == x.shape and torch.equal(x, before) and not torch.equal(y, x)


def test_augment_is_reproducible_with_same_seed():
    x = torch.rand(8, 3, 32, 32)
    assert torch.equal(augment(x, torch.Generator().manual_seed(1)), augment(x, torch.Generator().manual_seed(1)))
