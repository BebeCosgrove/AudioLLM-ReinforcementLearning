from transformers import (
    AutoProcessor,
    Qwen2AudioForConditionalGeneration,
)
from torch.utils.data import DataLoader
from peft import PeftModel
from accelerate import Accelerator
from accelerate.utils import gather_object

import torch
import json
import librosa
import time
import os


# ============================================================
# Configuration
# ============================================================

BATCH_SIZE = 4

MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"

LOCAL_MODEL_PATH = (
    "/data/not_backed_up/cosgrv/huggingface_cache/hub/"
    "models--Qwen--Qwen2-Audio-7B-Instruct/"
    "snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
)

CACHE_DIR = (
    "/data/not_backed_up/cosgrv/"
    "huggingface_cache/hub"
)

# AH Existence evaluation dataset
DATA_PATH = (
    "/data/not_backed_up/cosgrv/af3_project/ah_existence/perturbed_datasets/ah_existence_no_audio_test.json"
)

# Directory containing the original audio.
#
# JSON paths look like:
#     beaf_audio/example.wav
#
# and your actual structure is:
#     ah_existence/beaf_audio/beaf_audio/example.wav
#
# Therefore joining this directory with example["path"]
# gives the correct path.
AUDIO_BASE_DIR = (
    "/data/not_backed_up/cosgrv/af3_project/"
    "ah_existence/beaf_audio"
)

QWEN_CHECKPOINT = (
    "/data/not_backed_up/cosgrv/af3_project/"
    "mdpo_runs/qwen2/ah_existence_freq_mask/"
    "checkpoint-epoch-2"
)

OUTPUT_PATH = "qwen2_ah_existence_mdpo_results.json"


# ============================================================
# Extract yes/no from model output
# ============================================================

def extract_yes_no(text):
    """
    Convert Qwen's generated response into either:
        'yes'
        'no'
        None

    This handles responses such as:
        Yes
        yes.
        Yes, there is.
        No
        no.
    """

    text = text.strip().lower()

    if text.startswith("yes"):
        return "yes"

    if text.startswith("no"):
        return "no"

    return None


# ============================================================
# Evaluation
# ============================================================

def evaluate(
    model,
    unwrapped_model,
    processor,
    loader,
    accelerator,
    output_prefix,
):
    model.eval()

    correct = 0
    results = []

    sampling_rate = processor.feature_extractor.sampling_rate

    for batch_index, batch in enumerate(loader):

        conversations = []
        audios = []
        examples = []

        audio_load_start = time.time()

        # ----------------------------------------------------
        # Load audio and construct prompts
        # ----------------------------------------------------

        for example in batch:

            # JSON contains paths such as:
            # beaf_audio/example.wav
            audio_path = os.path.join(
                AUDIO_BASE_DIR,
                example["path"],
            )

            audio = librosa.load(
                audio_path,
                sr=sampling_rate,
                mono=True,
            )[0]

            # AH Existence question
            question = example["Q"]

            conversation = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Focus on the given audio and answer "
                                "the following question with exactly "
                                "one word: yes or no."
                            ),
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "audio",
                            "audio": audio,
                        },
                        {
                            "type": "text",
                            "text": question,
                        },
                    ],
                },
            ]

            conversations.append(conversation)
            audios.append(audio)
            examples.append(example)

        if accelerator.is_main_process:
            print(
                f"{output_prefix} batch {batch_index}: "
                f"loaded audio in "
                f"{time.time() - audio_load_start:.2f}s",
                flush=True,
            )

        # ----------------------------------------------------
        # Apply Qwen chat template
        # ----------------------------------------------------

        formatted_texts = processor.apply_chat_template(
            conversations,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = processor(
            text=formatted_texts,
            audio=audios,
            sampling_rate=sampling_rate,
            padding=True,
            return_tensors="pt",
        )

        inputs = {
            key: (
                value.to(accelerator.device)
                if isinstance(value, torch.Tensor)
                else value
            )
            for key, value in inputs.items()
        }

        # ----------------------------------------------------
        # Generate
        # ----------------------------------------------------

        generation_start = time.time()

        with torch.inference_mode():
            output_ids = unwrapped_model.generate(
                **inputs,
                max_new_tokens=3,
                do_sample=False,
            )

        if accelerator.is_main_process:
            print(
                f"{output_prefix} batch {batch_index}: "
                f"generation took "
                f"{time.time() - generation_start:.2f}s",
                flush=True,
            )

        # Qwen returns:
        #
        # [prompt tokens][generated tokens]
        #
        # Remove prompt tokens.
        prompt_length = inputs["input_ids"].shape[1]

        response_ids = output_ids[:, prompt_length:]

        predictions = processor.batch_decode(
            response_ids,
            skip_special_tokens=True,
        )

        # ----------------------------------------------------
        # Score predictions
        # ----------------------------------------------------

        for example, prediction in zip(
            examples,
            predictions,
        ):

            ground_truth = example["text"].strip().lower()

            predicted_answer = extract_yes_no(
                prediction
            )

            is_correct = (
                predicted_answer == ground_truth
            )

            results.append(
                {
                    "audio_path": example["path"],
                    "question": example["Q"],
                    "answer": ground_truth,
                    "raw_prediction": prediction,
                    "prediction": predicted_answer,
                    "correct": is_correct,
                    "perturbation": example.get(
                        "perturbation"
                    ),
                    "perturbation_setting": example.get(
                        "perturbation_setting"
                    ),
                }
            )

            if is_correct:
                correct += 1

    # ========================================================
    # Combine results from all GPUs
    # ========================================================

    local_correct = torch.tensor(
        [correct],
        device=accelerator.device,
        dtype=torch.long,
    )

    local_total = torch.tensor(
        [len(results)],
        device=accelerator.device,
        dtype=torch.long,
    )

    global_correct = (
        accelerator.gather(local_correct)
        .sum()
        .item()
    )

    global_total = (
        accelerator.gather(local_total)
        .sum()
        .item()
    )

    all_results = gather_object(results)

    overall_accuracy = (
        global_correct / global_total
        if global_total > 0
        else 0.0
    )

    # ========================================================
    # Additional yes/no statistics
    # ========================================================

    yes_correct = 0
    yes_total = 0

    no_correct = 0
    no_total = 0

    invalid_predictions = 0

    for result in all_results:

        if result["prediction"] is None:
            invalid_predictions += 1

        if result["answer"] == "yes":

            yes_total += 1

            if result["correct"]:
                yes_correct += 1

        elif result["answer"] == "no":

            no_total += 1

            if result["correct"]:
                no_correct += 1

    yes_accuracy = (
        yes_correct / yes_total
        if yes_total > 0
        else 0.0
    )

    no_accuracy = (
        no_correct / no_total
        if no_total > 0
        else 0.0
    )

    # ========================================================
    # Save results
    # ========================================================

    if accelerator.is_main_process:

        output = {
            "overall": {
                "accuracy": overall_accuracy,
                "correct": global_correct,
                "total": global_total,
            },

            "yes_accuracy": {
                "accuracy": yes_accuracy,
                "correct": yes_correct,
                "total": yes_total,
            },

            "no_accuracy": {
                "accuracy": no_accuracy,
                "correct": no_correct,
                "total": no_total,
            },

            "invalid_predictions": invalid_predictions,

            "results": all_results,
        }

        with open(
            OUTPUT_PATH,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                output,
                file,
                indent=2,
            )

        print(
            f"\n{output_prefix} overall accuracy: "
            f"{overall_accuracy:.4f} "
            f"({global_correct}/{global_total})",
            flush=True,
        )

        print(
            f"{output_prefix} YES accuracy: "
            f"{yes_accuracy:.4f} "
            f"({yes_correct}/{yes_total})",
            flush=True,
        )

        print(
            f"{output_prefix} NO accuracy: "
            f"{no_accuracy:.4f} "
            f"({no_correct}/{no_total})",
            flush=True,
        )

        print(
            f"{output_prefix} invalid predictions: "
            f"{invalid_predictions}",
            flush=True,
        )

        print(
            f"\nSaved results to {OUTPUT_PATH}",
            flush=True,
        )

    accelerator.wait_for_everyone()

    return {
        "overall_accuracy": overall_accuracy,
        "yes_accuracy": yes_accuracy,
        "no_accuracy": no_accuracy,
        "invalid_predictions": invalid_predictions,
    }


# ============================================================
# DataLoader
# ============================================================

def create_loader(data):

    return DataLoader(
        data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=lambda examples: examples,
        num_workers=0,
    )


# ============================================================
# Main evaluation
# ============================================================

def run_evaluation():

    accelerator = Accelerator(
        mixed_precision="bf16",
    )

    # --------------------------------------------------------
    # Load AH Existence dataset
    # --------------------------------------------------------

    with open(
        DATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    accelerator.print(
        f"Loaded {len(data)} AH Existence examples"


    )
    mdpo_loader = create_loader(data)

    # --------------------------------------------------------
    # Load Qwen2-Audio base model
    # --------------------------------------------------------

    training_base_model = (
        Qwen2AudioForConditionalGeneration
        .from_pretrained(
            LOCAL_MODEL_PATH,
            torch_dtype=torch.bfloat16,
            cache_dir=CACHE_DIR,
            trust_remote_code=True,
        )
    )

    # --------------------------------------------------------
    # Load trained LoRA adapter
    # --------------------------------------------------------

    training_model = PeftModel.from_pretrained(
        training_base_model,
        QWEN_CHECKPOINT,
    )

    training_model.config.use_cache = True

    accelerator.print(
        "Adapter loaded successfully"
    )

    

    # --------------------------------------------------------
    # Processor
    # --------------------------------------------------------

    # Use checkpoint processor if one was saved.
    # Otherwise use the original Qwen processor.

    try:

        mdpo_processor = (
            AutoProcessor.from_pretrained(
                QWEN_CHECKPOINT,
                cache_dir=CACHE_DIR,
                trust_remote_code=True,
            )
        )

        accelerator.print(
            "Loaded processor from checkpoint"
        )

    except Exception:

        mdpo_processor = (
            AutoProcessor.from_pretrained(
                LOCAL_MODEL_PATH,
                cache_dir=CACHE_DIR,
                trust_remote_code=True,
            )
        )

        accelerator.print(
            "Loaded processor from base Qwen model"
        )

    # --------------------------------------------------------
    # Prepare distributed evaluation
    # --------------------------------------------------------

    training_model, mdpo_loader = (
        accelerator.prepare(
            training_model,
            mdpo_loader,
        )
    )

    training_unwrapped_model = (
        accelerator.unwrap_model(
            training_model
        )
    )

    accelerator.print(
        "Starting Qwen2-Audio mDPO AH Existence evaluation"
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    mdpo_accuracy = evaluate(
        model=training_model,
        unwrapped_model=training_unwrapped_model,
        processor=mdpo_processor,
        loader=mdpo_loader,
        accelerator=accelerator,
        output_prefix="Qwen2 mDPO AH Existence",
    )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    if accelerator.is_main_process:

        print(
            "\nFinal results",
            flush=True,
        )

        print(
            f"Overall accuracy: "
            f"{mdpo_accuracy['overall_accuracy']:.4f}",
            flush=True,
        )

        print(
            f"YES accuracy: "
            f"{mdpo_accuracy['yes_accuracy']:.4f}",
            flush=True,
        )

        print(
            f"NO accuracy: "
            f"{mdpo_accuracy['no_accuracy']:.4f}",
            flush=True,
        )

        print(
            f"Invalid predictions: "
            f"{mdpo_accuracy['invalid_predictions']}",
            flush=True,
        )

    accelerator.wait_for_everyone()


if __name__ == "__main__":
    run_evaluation()