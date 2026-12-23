# Eksperimen revisi: rotation equivariance dan fairness

Paket ini menambah eksperimen baru. Skrip training, checkpoint, dan angka manuskrip
lama tidak diubah. Jalankan dari root repo di environment DGX yang sudah disiapkan.

## Perbandingan yang disiapkan

`plan.example.json` memuat lima kondisi:

- `ct_se2_rot`: C8, tiga slice, focal + Dice + boundary.
- `mod_se2_a2_rot`: C8, satu slice, focal + Dice. Ini mempertahankan definisi
  pembanding A2 pada skrip tabel lokal, bukan klaim reproduksi resmi paper Mod-SE(2).
- `plain_rot`: U-Net non-equivariant + rotation augmentation.
- `plain_no_rot`: U-Net non-equivariant tanpa rotation augmentation.
- `ct_se2_no_rot`: CT-SE(2) tanpa rotation augmentation.

Empat kondisi CT/plain membentuk kontrol 2×2. Input, loss, preprocessing, split,
optimizer, jumlah epoch, scheduler, threshold, dan aturan checkpoint sama.
Pasangan CT versus Mod adalah perbandingan metode penuh: input dan boundary loss
memang berbeda. Jangan gunakan pasangan tersebut sendirian untuk mengatribusikan
peningkatan ke equivariance.

Kontrol plain baru mengikuti empat level encoder/decoder, bilinear upsampling,
dua konvolusi per blok, BatchNorm dan ReLU pada model C8. Ini berbeda dari kelas
StandardUNet lama yang memiliki tiga downsampling. Lebar plain dihitung untuk
mendekatkan jumlah parameter trainable ke CT-SE(2); bukan ditebak dari jumlah channel.
Parameter matching tidak menyamakan FLOPs, penggunaan memori atau waktu training.
Catat biaya tersebut secara terpisah. Ini belum merupakan rerun seluruh benchmark
Harmonic/nnU-Net/Attention/TransUNet.

## Penyesuaian pipeline dan sumber nilainya

Nilai pada contoh plan adalah protokol usulan yang bisa diperiksa sebelum training:
AdamW, LR `1e-4`, weight decay `1e-4`, 150 epoch, batch 8 × accumulation 4,
class weights `[1,10]`, scheduler plateau, dan loss `0.5 focal + 2 Dice + 0.5 boundary`
diambil dari konfigurasi ablation/CT-SE(2) di repo. Mod A2 menghilangkan boundary.
Tidak ada early stopping agar semua kondisi menerima budget epoch yang sama.
Checkpoint dipilih hanya menurut validation IoU; threshold tetap 0.5.

Protokol augmentation baru sengaja terbatas dan sama untuk semua kontrol:
normalisasi min–max bersama dalam stack native, horizontal flip `p=0.5`, serta
rotasi uniform `[-15°,15°]` dengan `p=0.5` hanya pada arm `rotation=true`.
Tidak ada CLAHE, resize, noise, elastic, grid distortion, ataupun augmentasi tersembunyi.
Ini adalah controlled rerun baru, bukan replay identik training lama. Batas sudut,
probabilitas, seed `[42,43,44]`, dan precision float32 tertulis dalam plan dan dapat
diubah sebelum run; semuanya menjadi bagian identitas checkpoint. Mengubah plan
setelah training akan membuat resume/evaluasi ditolak.

## 1. Data yang wajib disediakan

Tidak ada pembagian otomatis 85/15, inferensi ID subjek dari nama folder, download
data, ataupun asumsi voxel 0.5/5 mm. Siapkan daftar pasien menggunakan header
`patients.template.csv`. Isi satu baris per scan:

- `subject_id`: identitas subjek stabil, termasuk bila punya beberapa scan/kunjungan.
- `patient_id`: nama folder scan pada workspace NPY.
- `dataset`: label eksplisit, misalnya `ct` atau `ctc`; tidak diinferensikan dari prefix.
- `split`: `train`, `validation`, atau `test` dari manifest yang disetujui.
- `spacing_x_mm`, `spacing_y_mm`, `spacing_z_mm`: spacing grid NPY/mask yang dievaluasi.
  X mengikuti kolom, Y baris, dan Z jarak antar-slice, bukan otomatis SliceThickness.
- `geometry_source`: asal spacing dan penyesuaian preprocessing, misalnya metadata
  NIfTI/DICOM dan catatan resampling. Harus diisi; bukan bukti otomatis bahwa nilai benar.

Semua scan satu subjek wajib berada pada split yang sama. Jika test set sudah
dipakai untuk memilih checkpoint, threshold, atau melaporkan beberapa percobaan,
jangan menamainya untouched test set. Tentukan split yang sah bersama pemilik data.
Skrip hanya bisa memeriksa manifest yang diberikan, bukan riwayat pemakaian datanya.

Gunakan file NPY 2D dengan mask binary, seluruh pasangan slice tersedia dan berurutan,
serta grid square yang sama dengan sisi kelipatan 16. Tidak ada resize implisit.
Jika data belum sesuai, tetapkan protokol preprocessing bersama untuk semua arm,
buat workspace baru, dan sesuaikan spacing efektifnya sebelum membuat manifest.

Untuk mengekspansi daftar pasien menjadi manifest slice:

```bash
python -m experiments.rotation_revision.build_manifest \
  --patients /PATH/patients_confirmed.csv \
  --data-root /raid/D13K48009/Clara/local_ct_workspace_full \
  --slice-regex 'PATTERN_DENGAN_GROUP_NAMED_SLICE' \
  --output /PATH/slices_confirmed.csv
```

Ganti regex sesuai nama file yang benar-benar ada. Contoh hanya jika namanya
berakhir `_z013_img.npy`: `'_z(?P<slice>\d+)_img\.npy$'`.
Builder tidak menetapkan split atau spacing. Manifest slice juga boleh dibuat langsung
dengan kolom pada header builder, termasuk `slice_index,image_path,mask_path`.

## 2. Audit dan ukur kapasitas

Environment memerlukan Python >=3.10, PyTorch dengan `torch.amp.GradScaler`, NumPy,
SciPy, OpenCV dan escnn. Paket ini tidak mengimpor entry point training lama yang
mengubah signal handler. Tidak ada library yang diinstal otomatis.

```bash
python -m experiments.rotation_revision.run audit \
  --plan experiments/rotation_revision/plan.example.json \
  --manifest /PATH/slices_confirmed.csv \
  --data-root /raid/D13K48009/Clara/local_ct_workspace_full --dataset ct

python -m experiments.rotation_revision.match_capacity \
  --plan experiments/rotation_revision/plan.example.json \
  --output /PATH/rotation_plan_matched.json --tolerance 0.10

CUDA_VISIBLE_DEVICES=GPU_YANG_DIIZINKAN python -m experiments.rotation_revision.run preflight \
  --plan /PATH/rotation_plan_matched.json --manifest /PATH/slices_confirmed.csv \
  --data-root /raid/D13K48009/Clara/local_ct_workspace_full --dataset ct --device cuda:0
```

Tolerance `0.10` adalah kriteria kapasitas usulan (rasio parameter maksimum 1.10),
bukan fakta yang telah diukur di DGX. Perintah matching membuat plan baru dan
melaporkan jumlah parameter serta lebar plain terpilih. Training memeriksa rasio
aktual terhadap plan. Preflight membangun model, memeriksa forward/backward dan
melaporkan memori puncak untuk satu sampel; ini bukan benchmark latency formal
dan belum membuktikan batch 8 muat. Jika perlu menurunkan microbatch, ubah untuk
semua arm dan sesuaikan accumulation sebelum training. Jangan menjalankan GPU
yang sedang dipakai pekerjaan lain.

Audit membaca semua array, memeriksa shape, finite values, label binary, slice yang
hilang, spacing konstan per scan, dan leakage subjek dalam manifest. Hash data,
manifest, plan, kode dan versi environment disimpan. Jika file hilang, tidak ada
penggantian sampel acak atau skip pasien secara diam-diam.

## 3. Training DGX

### Sekali jalan di background: audit sampai perbandingan

Aktifkan environment Python DGX terlebih dahulu, lalu dari root repo:

```bash
python -m experiments.rotation_revision.auto_dgx \
  --plan experiments/rotation_revision/plan.example.json \
  --manifest /PATH/slices_confirmed.csv \
  --data-root /raid/D13K48009/Clara/local_ct_workspace_full \
  --dataset ct --gpu GPU_YANG_DIIZINKAN --tolerance 0.10 \
  --output /PATH/rotation_auto_run_01 --background
```

Ganti path dan GPU sesuai data aktual. Manifest split/spacing tetap harus diisi
sebelum peluncuran. Launcher membekukan input plan, menjalankan audit, capacity
matching, preflight seluruh model, lalu training dan evaluasi setiap arm/seed,
diakhiri perbandingan seluruh hasil. Pada contoh plan, 15 run diproses berurutan.
Proses background memakai environment Python aktif dan tetap berjalan setelah
terminal/SSH ditutup. Tidak perlu menunggu tiap run atau memulai evaluasi manual.

Pantau hasil melalui:

```bash
tail -f /PATH/rotation_auto_run_01/pipeline.log
cat /PATH/rotation_auto_run_01/status.json
```

Status akhir `COMPLETED` berarti seluruh pipeline berhasil; `FAILED` mencantumkan
tahap dan error. Launcher berhenti pada kegagalan, tidak melewati run yang gagal.
Output harus folder baru untuk mencegah dua proses menulis hasil yang sama.
Tidak ada restart otomatis setelah reboot/OOM/terminasi paksa; periksa log dan
gunakan prosedur resume manual di bawah dengan `plan_matched.json` serta output
`/PATH/rotation_auto_run_01/runs`. Folder `comparison` berisi laporan akhir.

### Menjalankan tahap secara manual

Lima arm × tiga seed = 15 run per dataset pada contoh plan. Wrapper menjalankannya
berurutan pada satu GPU yang dipilih. Tidak memulai eksperimen pada GPU otomatis.

```bash
bash experiments/rotation_revision/run_dgx.sh \
  /PATH/rotation_plan_matched.json /PATH/slices_confirmed.csv \
  /raid/D13K48009/Clara/local_ct_workspace_full ct \
  /PATH/rotation_results GPU_YANG_DIIZINKAN train
```

Jalankan dalam `tmux`, atau gunakan `nohup ... > /PATH/rotation_training.log 2>&1 &`
dengan perintah yang sama. Untuk melanjutkan run yang terputus, ganti aksi `train`
menjadi `resume`. Run yang belum dimulai akan dimulai; checkpoint run yang telah
dimulai memerlukan `last.pt` dan `best.pt` yang konsisten. Perbedaan plan, kode,
data, seed atau manifest akan menggagalkan resume. RNG, optimizer, scheduler,
scaler, epoch dan best score ikut disimpan. Accumulation terakhir yang tidak penuh
tetap di-step dengan pembagi jumlah sampel aktual.

Training tidak membaca label test untuk optimisasi atau pemilihan checkpoint;
audit tetap membaca file untuk integritas. Tidak ada test-time tuning atau TTA.

## 4. Evaluasi dan hasil perbandingan

Setelah training selesai dan protokol dikunci:

```bash
bash experiments/rotation_revision/run_dgx.sh \
  /PATH/rotation_plan_matched.json /PATH/slices_confirmed.csv \
  /raid/D13K48009/Clara/local_ct_workspace_full ct \
  /PATH/rotation_results GPU_YANG_DIIZINKAN evaluate

python -m experiments.rotation_revision.compare \
  --root /PATH/rotation_results --plan /PATH/rotation_plan_matched.json \
  --dataset ct --split test --output /PATH/rotation_comparison
```

Untuk satu arm, gunakan `run train|evaluate --arm plain_rot --seed 42 --output ...`
ditambah argumen plan/manifest/data-root/dataset/device yang sama. `evaluate`
mendukung `--split validation` dan `--save-predictions`; tidak ada auto threshold tuning.
Evaluasi menolak output yang sudah ada. Jika run evaluasi terputus, arsipkan folder
parsial terlebih dahulu sebelum mengulang; jangan mencampur file dari dua run.

Output tiap run:

- `run.json`, `history.jsonl`, `best.pt`, `last.pt`.
- `evaluation_test/patient_metrics.csv`: full-volume per-scan Dice, IoU,
  lesion sensitivity/precision/F1 counts, FP lesions, slice lesion-count accuracy,
  tracking, HD95 dan volume fisik, berikut spacing/source.
- `rotation_metrics.csv`: sudut, Dice/IoU pada disk pusat yang sama, MAE antara
  `f(Rx)` dan `R f(x)`, serta relative L2. Sudut 90° menggunakan rotasi grid exact;
  45° dan sudut lainnya menggunakan bilinear interpolation (mask nearest).
- `summary.json`: agregasi native full-FOV, ICC(2,1) absolute agreement volume
  **per scan**, Bland–Altman bias/LoA dan bootstrap subjek. Bukan ICC dari hanya
  pasangan lesi yang berhasil cocok.

Lesi memakai komponen 3D dan maximum-cardinality one-to-one IoU matching;
threshold overlap dan connectivity tertulis pada plan. Fragmentasi dihitung per
GT track, merging per prediction track dengan denominator berbeda yang eksplisit.
HD95 one-empty tidak diberi angka palsu: jumlah kegagalannya dilaporkan bersama
median both-nonempty. Both-empty dicatat tersendiri. Definisi ini mungkin berbeda
dari tabel lama; hitung ulang semua kolom dengan evaluator yang sama.

Output perbandingan mencakup `clinical_by_run.csv`, `rotation_by_run.csv`, mean/SD
antar-seed dan paired subject-bootstrap Dice differences untuk efek equivariance,
augmentation, interaksinya, serta CT versus Mod. Perbandingan menolak cohort atau
manifest berbeda. Interval paired tersebut bersyarat pada seed training yang
terdaftar; bukan pembuktian matematis atau klaim signifikansi otomatis.

## Batas verifikasi paket

Skrip dan tes CPU dengan data sintetis bisa diperiksa di lokal. File raw dataset,
manifest split/geometry yang disahkan, checkpoint DGX dan GPU tidak tersedia di
workspace lokal ini. Forward/backward escnn dan training/evaluasi hasil sebenarnya
harus lolos preflight di DGX. Tidak ada angka hasil eksperimen baru yang diisi
sebelum run tersebut. Nama CT-SE(2) di repo memakai grup rotasi **C8** pada citra
planar; pengujian ini mengukur equivariance empiris output, bukan menjamin exact
continuous SE(2) equivariance untuk pooling, padding dan seluruh jaringan.
