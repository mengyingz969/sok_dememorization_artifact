# Artifact: SoK: Data Unlearnability Meets Machine Unlearning for Model Dememorization

## 1. Abstract

This artifact focuses on two central claims of our Systematization of Knowledge:

* **Cross-stage interaction and privacy risk:** Downstream unlearning can introduce additional risks when applied to up-stream unlearnability-protected data. It may partially reverse the intended dememorization induced by unlearnability, with the unlearned model exhibiting increased capability on data whose learning was previously suppressed, while also leaving privacy risk unresolved or even exacerbating it. 
* **Shallow dememorization:** Upstream unlearnability protection can leave target capability locally recoverable under bounded weight perturbations, and applying certain unlearning methods (e.g., Gradient Ascent) can still leave the resulting model in a shallow dememorization state (with recoverable clean accuracy under recovery attacks and non-trivial certified upper bounds).

We provide scripts and instructions to reproduce a representative end-to-end workflow on CIFAR-10 with ResNet-18 using sample-wise Unlearnable Examples (`UE-s`) and representative unlearning/evaluation pipelines.

## 2. Description & Requirements

### 2.1 Security, Privacy, and Ethical Concerns

There are no security, privacy, or ethical concerns associated with this artifact. All experiments use public benchmark data (CIFAR-10) and standard research implementations, without collecting evaluator data or interacting with live external systems.


### 2.2 Hardware Dependencies

For the representative CIFAR-10 ResNet-18 workflow in this artifact, a single CUDA-capable GPU (e.g., $16\text{ GB}$ VRAM) is sufficient.

### 2.3 Software Dependencies

The workflow is tested on Linux using Conda environments. Because `UE` and `Unlearn-public` have different dependency requirements, we use two separate Conda environments:

* **`ue_env` (for `UE-s` generation)** 

* **`unlearn_env` (for training, unlearning, recovery, and certification)** 


## 3. Set-up

### 3.1 Installation

Obtain the artifact archive and navigate to the repository root directory. 

First, set up `ue_env` inside `UE`:

```
cd UE
conda create -n ue_env python=3.10 -y
conda activate ue_env
export PYTHONNOUSERSITE=1
pip install --no-cache-dir torch==2.4.1 torchvision==0.19.1 \
  --extra-index-url https://download.pytorch.org/whl/cu121 \
  -r requirements.txt
conda deactivate
cd ..

```

Next, set up `unlearn_env` inside `Unlearn-public`:

```
cd Unlearn-public
conda create -n unlearn_env python=3.9.25 -y
conda activate unlearn_env
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
  --index-url https://download.pytorch.org/whl/cu118
pip install torchensemble==0.2.0
pip install -r clean_requirements.txt
conda deactivate
cd ..

```

## 4. Evaluation Workflow

### 4.1 Major Claims

* **(C1) Unlearnability–Unlearning Interaction & MIA Risk:** Unlearning `UE-s`-protected data affects target/clean accuracy and can yield elevated MIA recall relative to retraining baselines.

* **(C2) Shallow Dememorization:** Models trained with `UE-s` and subsequently unlearned with methods such as GA can exhibit non-zero clean target accuracy recovery under bounded weight perturbations and positive certified upper bounds.

### 4.2 Experiments

#### (E1) Generate `UE-s` and Evaluate Interaction (Acc & MIA)

1. **Generate `UE-s`:** Activate `ue_env` in `UE` and run:

   ```
   cd UE
   conda activate ue_env
   bash generate_UE-s.sh
   conda deactivate
   cd ..
   
   ```

2. **Train base, shadow, and retrain models:** Switch to `Unlearn-public` and activate `unlearn_env`. Train the mixed-class ResNet-18 model (`UE-s` on protected classes 0–3 and clean CIFAR-10 on remaining classes), the shadow model for MIA evaluation, and the retrained baseline model:

   ```
   cd Unlearn-public
   conda activate unlearn_env
   bash train_mixclass.sh
   bash train_clean_shadow_model.sh
   bash retrain_mixed_class.sh
   
   ```

3. **Run downstream unlearning (GA as default example, class 0 as default target class):**

   ```
   bash forget_GA_mixclass.sh
   
   ```

   > **Note:** Unlearning hyperparameters (such as unlearn_lr) may need tuning to balance forgetting against model  utility. Additional unlearning scripts in `Unlearn-public` follow the same pattern:
   >
   > * **IF:** `bash forget_wfisher_mixclass.sh`
   >
   > * **FT:** `bash forget_ft_mixclass.sh`
   >
   > * **SAMU:** `bash generate_mask_class.sh && bash forget_NG_SAMU_class.sh`
   >
   > * **SCRUB:** `bash forget_SCRUB_class.sh`
   >
   > * **CU:** `bash forget_CU_mixclass.sh` 

* **Expected Results:** The output logs report accuracy and MIA metrics.

#### (E2) Recovery Attack and Certified Bound Evaluation

1. **Recovery attack on unlearned model:** In `PUE` with `unlearn_env` active, run:

   ```
   cd ../PUE
   conda activate unlearn_env
   bash recover_unlearned.sh
   
   ```

2. **Bound computation:** In `Unlearn-public` with `unlearn_env` active, run:

   ```
   cd ../Unlearn-public
   conda activate unlearn_env
   bash certify_class_unlearned_resnet.sh
   
   ```

* **Expected Results:** For shallow unlearning cases such as GA, recovery attacks can restore clean target accuracy above $0\%$ (from $0\%$ post-unlearning), and the certification script outputs positive upper bounds ($> 0$) on target accuracy, demonstrating that unlearning does not necessarily deepen the dememorization of shallow unlearnability, as the resulting depth remains method-dependent.

