# HuBERT Destekli 3 Kollu Açıklanabilir Ses Deepfake Tespit Sistemi (`script/hubert_branch`)

Bu modül, **Şekil 1, Şekil 2 ve Şekil 3** teknik tasarım dokümanındaki bütünleşik mimariyi (`Foundation XAI + OpenSMILE/SHAP + HuBERT Base SSL + Integration LLM`) ve **E1–E8** deney planını uygular.

## 1. Ortam Aktivasyonu (Windows + CUDA `.venv`)

```powershell
.\.venv\Scripts\Activate.ps1
```

## 2. Veri Seti İndirme (`PartialSpoof v1.2`)

Protokoller, VAD gerçek zaman damgaları (`vad/`), segment etiketleri (`segment_labels/`) ve ses setleri (`dev`, `train`, `eval`) disk-dostu biçimde (arşivler açıldıktan hemen sonra silinerek) indirilir:

```powershell
# Protokoller + VAD + Segment Etiketleri + Dev & Train
.\.venv\Scripts\python.exe -m script.hubert_branch.download_partialspoof --splits protocols vad segment_labels dev train

# Son test aşaması için Eval seti (5.5 GB arşiv)
.\.venv\Scripts\python.exe -m script.hubert_branch.download_partialspoof --splits eval
```

## 3. Mimari Doğrulama Testi

```powershell
# Hızlı matematiksel, protokol, min t-DCF ve VAD IoU doğrulaması
.\.venv\Scripts\python.exe -m script.hubert_branch.verify_pipeline

# Canlı GPU testi (HuBERT Base + Yerel Qwen inputs_embeds soft-token enjeksiyonu)
.\.venv\Scripts\python.exe -m script.hubert_branch.verify_pipeline --with_models
```

## 4. Deney Planı Komutları (`E1 – E8`)

### Aşama 1: Kol A — Deepfake Sınıflandırma (`E1 – E4`, `E8`)
```powershell
# E1: HuBERT Base (Frozen, Layer 12) + Mean/Std Pooling (1536d) + MLP
.\.venv\Scripts\python.exe -m script.hubert_branch.train_stage1_mlp --exp_name E1_hubert_meanstd

# E2: Katman karşılaştırması (Layer 6, 8, 10, 12)
.\.venv\Scripts\python.exe -m script.hubert_branch.train_stage1_mlp --exp_name E2_hubert_layer8 --ssl_layer 8

# E3: Attentive Statistics Pooling (1536d)
.\.venv\Scripts\python.exe -m script.hubert_branch.train_stage1_mlp --exp_name E3_hubert_attentive --pooling attentive

# E4: Son 2 Transformer katmanı fine-tuning
.\.venv\Scripts\python.exe -m script.hubert_branch.train_stage1_mlp --exp_name E4_hubert_ft2 --unfreeze_last_n 2 --epochs 6

# E8: Backbone karşılaştırması (Wav2Vec2 Base / WavLM Base)
.\.venv\Scripts\python.exe -m script.hubert_branch.train_stage1_mlp --exp_name E8_wav2vec2_base --ssl_model facebook/wav2vec2-base
.\.venv\Scripts\python.exe -m script.hubert_branch.train_stage1_mlp --exp_name E8_wavlm_base --ssl_model microsoft/wavlm-base
```

### Kanıt Havuzu Birleştirme (`Foundation XAI + OpenSMILE SHAP + SSL Metadata`)
```powershell
# Train ve Dev için 3 kollu kanıt JSONL üretimi (--compute_missing_xai eksik XAI/SHAP kanıtlarını Windows üzerinde otomatik hesaplar)
.\.venv\Scripts\python.exe -m script.hubert_branch.collect_evidence --split train --ssl_metadata_json outputs/hubert_branch/metadata/E1_hubert_meanstd_train_ssl_metadata.json
.\.venv\Scripts\python.exe -m script.hubert_branch.collect_evidence --split dev --ssl_metadata_json outputs/hubert_branch/metadata/E1_hubert_meanstd_dev_ssl_metadata.json --compute_missing_xai --max_samples 100
```

### Aşama 2 & 3: Kol B — Projection Layer Hizalama ve LLM Açıklama Üretimi (`E5 – E7`)
```powershell
# E5: Yalnızca SSL sınıflandırma metaverisi (soft-token kapalı)
.\.venv\Scripts\python.exe -m script.hubert_branch.train_stage2_proj --exp_name E5_metadata_only --mode metadata_only --eval_jsonl outputs/hubert_branch/metadata/evidence_dev.jsonl --skip_train

# E6: Projection Layer (768 -> d_LLM) eğitimi + LLM soft tokens
.\.venv\Scripts\python.exe -m script.hubert_branch.train_stage2_proj --exp_name E6_soft_tokens --mode soft_tokens --train_jsonl outputs/hubert_branch/metadata/evidence_train.jsonl --eval_jsonl outputs/hubert_branch/metadata/evidence_dev.jsonl

# E7: 3 Kollu Tam Füzyon (Foundation XAI + OpenSMILE SHAP + HuBERT Soft Tokens & Metadata)
.\.venv\Scripts\python.exe -m script.hubert_branch.train_stage2_proj --exp_name E7_full_3arm_fusion --mode full_fusion --train_jsonl outputs/hubert_branch/metadata/evidence_train.jsonl --eval_jsonl outputs/hubert_branch/metadata/evidence_dev.jsonl
```

### Nicel ve Nitel Değerlendirme (`EER, min t-DCF, Temporal IoU, Inside Accuracy, Faithfulness`)
```powershell
.\.venv\Scripts\python.exe -m script.hubert_branch.evaluate_all `
  --exp_name E7_full_3arm_fusion `
  --split dev `
  --ssl_metadata_json outputs/hubert_branch/metadata/E1_hubert_meanstd_dev_ssl_metadata.json `
  --generated_jsonl outputs/hubert_branch/explanations/E7_full_3arm_fusion_generated.jsonl `
  --stage1_ckpt outputs/hubert_branch/checkpoints/E1_hubert_meanstd_best.pt
```
