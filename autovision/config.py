from dataclasses import dataclass


def class_folder(query: str) -> str:
    name = "_".join(query.lower().split())
    if not name or name in {".", ".."} or any(sep in name for sep in ("/", "\\", ":")):
        raise ValueError(f"Invalid class name: {query!r}")
    return name


@dataclass
class Blueprint:
    images_dir: str = "images"
    model_path: str = "best_model.pt"
    backbone: str = "efficientnet_b0"
    freeze_backbone: bool = True
    img_size: int = 224
    epochs: int = 10
    batch_size: int = 32
    lr: float = 1e-3
    val_split: float = 0.15
    classes: tuple[str, ...] | None = None
