# 🎤 Yapay Sinir Ağları Dönem Projesi — Sunum Konuşma Metni ve Soru-Cevap Rehberi

> **Değerlendirme Formu Stratejisi (100 Tam Puan İçin):**
> Hocanın değerlendirme formunda **Grup Çalışması 60 Puan** (Veri seti 10p, Mimari karşılaştırma 15p, Hiperparametre & Overfitting 15p, Metrikler & Confusion Matrix 10p, Grad-CAM XAI 5p, Arayüz/Kod/Rapor 5p) ve **Bireysel Puan 40 Puan** (Sunum 10p, **Soru-Cevap: Geri yayılım/Aktivasyon/Kayıp/Optimizasyon 20p**, Kod hâkimiyeti 10p) olarak ayrılmış.  
> Hem **2 kişilik dengeli görev dağılımını** (Enes & Metehan) hem de hocanın puan vereceği tüm anahtar kelimeleri doğal konuşma dilinde metne yerleştirdim.

---

## 🗺️ Sunum Akış Planı (Yaklaşık 8–10 Dakika)

| Aşama | Ekran / Açık Dosya | Konuşmacı | Kapsanan Değerlendirme Ölçütü |
| :--- | :--- | :--- | :--- |
| **1. Giriş & Problem** | Streamlit Üst Ekranı | **1. Öğrenci (Enes)** | **Ölçüt 1:** Gerçek mühendislik problemi |
| **2. Veri Seti & Colab Eğitim (`ipynb`)** | `drone_vs_kus.ipynb` | **1. Öğrenci (Enes)** | **Ölçüt 1, 2, 3:** Veri ön işleme, T4 GPU, Baseline CNN vs MobileNetV2, Overfitting önlemleri |
| **3. Mimari & Hiperparametre Kıyaslaması** | Streamlit **Sekme 1** | **1. Öğrenci (Enes)** | **Ölçüt 2 & 3:** Hiperparametre karşılaştırma tablosu (15p) |
| **4. Öğrenme Eğrileri & Hata Matrisi** | Streamlit **Sekme 2** | **2. Öğrenci (Metehan)** | **Ölçüt 3 & 4:** Loss/Acc eğrileri, Accuracy, F1, Confusion Matrix yorumu (10p) |
| **5. Canlı Test, Grad-CAM (XAI) & CCTV** | Streamlit **Sekme 3 & 4** | **2. Öğrenci (Metehan)** | **Ölçüt 5 & 6:** Grad-CAM açıklanabilirlik (5p) + Yeni veriyle canlı test & arayüz (5p) |

---

## 🗣️ BÖLÜM 1: Giriş, Veri Seti ve Google Colab (`drone_vs_kus.ipynb`) Anlatımı
*(Konuşmacı Önerisi: 1. Öğrenci — Enes | Ekranda önce Streamlit başlığı görünür, sonra `drone_vs_kus.ipynb` açılır)*

### 1.1. Projenin Amacı ve Ne İşe Yaradığı
> "Sayın Hocam, arkadaşlar merhaba. Dönem projemizde **Hava Sahası Güvenliğinde Casus Drone (İHA) ve Kuş Ayrımı** yapan, **Açıklanabilir Yapay Zeka (Grad-CAM)** destekli bir karar destek sistemi geliştirdik.
>
> Bildiğiniz gibi askeri üsler, havalimanları ve kritik tesislerin korunmasında alçak irtifada uçan mikro İHA'ların erken tespiti çok kritik. Ancak gökyüzünde uzaktan bakıldığında kuşlar ve dronelar boyut ve siluet olarak birbirine çok benziyor. Klasik hareket sensörleri her geçen kuşa yanlış alarm (False Positive) üretiyor ya da gerçek bir İHA'yı kuş sanıp kaçırabiliyor (False Negative). Biz bu problemi çözmek için hem tekil fotoğraflarda hem de canlı kamera/CCTV akışlarında kuş ve drone ayrımı yapan, aynı zamanda kararını nereye bakarak verdiğini ısı haritasıyla açıklayan bir derin öğrenme sistemi kurduk."

### 1.2. Veri Seti ve Google Colab (T4 GPU) Eğitim Süreci (`drone_vs_kus.ipynb` üzerinden göstererek)
*(Ekranda `drone_vs_kus.ipynb` dosyasını yukarıdan aşağı yavaşça kaydırarak anlatın)*

> "Model eğitim aşamasını yerel bilgisayarda vakit kaybetmemek adına **Google Colab üzerinde yüksek RAM ve NVIDIA T4 GPU** donanımı kullanarak gerçekleştirdik. Eğitim kodlarımızın tamamı buradaki Jupyter Notebook dosyamızda yer alıyor:
>
> 1. **Veri Kaynağı ve Temizlik (Hücre 2):** Veri setimizi **Kaggle** platformundaki *'Drone vs Bird'* veri setinden indirdik. İçerisinde farklı hava koşulları, uzaklıklar ve açılarda çekilmiş toplam **4.104 adet RGB görsel** bulunuyor. Eğitim sırasında bozuk bir görsel yüzünden TensorFlow'un çökmemesi için önce `PIL.Image.verify()` ile tüm klasörü tarayıp bozuk dosyaları otomatik temizledik.
> 2. **Üçlü Veri Ayrımı ve Veri Sızıntısını Önleme (Hücre 3):** Modelin ezberlemesini önlemek ve adil bir test yapmak için 4.104 görseli sabit `SEED = 42` tohumuyla **%80 Eğitim (3.284 görsel)**, **%10 Doğrulama (404 görsel)** ve eğitimde hiç kullanılmayan **%10 Bağımsız Test (416 görsel)** olarak üçe ayırdık. Ayrıca T4 GPU'yu tam kapasite beslemek için `cache()` ve `prefetch(AUTOTUNE)` optimizasyonlarını kullandık.
> 3. **Veri Çoğaltma — Data Augmentation (Hücre 3):** Modelin farklı açılardan gelen droneları tanıması için `RandomFlip`, `RandomRotation(0.2)` ve `RandomZoom(0.2)` katmanları ekledik. Bu katmanlar **sadece eğitim sırasında** çalışıyor, doğrulama ve test setinde otomatik devre dışı kalarak veri sızıntısını (data leakage) engelliyor.
> 4. **İki Farklı Mimari Karşılaştırması (Hücre 5 ve 6):** Değerlendirme kriterlerimiz doğrultusunda Transfer Öğrenmenin ne kadar fark yarattığını kanıtlamak için iki ayrı model eğittik:
>    - **İlk modelimiz sıfırdan kurduğumuz 3 bloklu Referans (Baseline) CNN modeli:** `32, 64 ve 128` filtreli `Conv2D + MaxPooling` katmanlarından oluşuyor.
>    - **İkinci ve ana modelimiz ise MobileNetV2 (Transfer Learning):** ImageNet üzerinde milyonlarca görselle eğitilmiş MobileNetV2 omurgasını `trainable = False` yaparak dondurduk (**Feature Extraction**). Üzerine `Flatten` yerine parametre patlamasını önleyen `GlobalAveragePooling2D`, aşırı öğrenmeyi engelleyen `%50 Dropout` ve tek nöronlu `Sigmoid` çıkış katmanı ekledik.
> 5. **Metriklerin ve Modelin Dışa Aktarılması (Hücre 7 ve 8):** Her iki modeli de `Adam` optimizasyonu, `Binary Cross-Entropy` kayıp fonksiyonu ve `patience=4` sabırlı **EarlyStopping** ile maksimum 15 epoch eğittik. Eğitim bittikten sonra bağımsız test kümesi üzerindeki tüm metrikleri ve hata matrislerini `metrics.json` olarak, en başarılı modelimiz olan MobileNetV2'yi ise `drone_bird_model.keras` olarak kaydedip yerel Streamlit arayüzümüze aktardık."

### 1.3. Streamlit Sekme 1 — Hiperparametre Tablosu Özeti
*(Streamlit'e geçip **1️⃣ Veri Seti, Mimari & Hiperparametreler** sekmesini gösterin)*

> "Şimdi geliştirdiğimiz Streamlit karar destek arayüzüne geçiyoruz. İlk sekmemizde az önce Colab'da anlattığımız veri dağılımını ve **Hiperparametre Karşılaştırma Tablomuzu** özetledik. Burada dikkat çekmek istediğim en önemli nokta parametre verimliliği: Baseline CNN'de 93 bin parametrenin tamamını sıfırdan eğitmemize rağmen düşük başarı aldık; MobileNetV2'de ise 2.25 milyon parametreyi dondurup **yalnızca son katmandaki 1.281 parametreyi eğiterek** çok daha üstün bir genelleme gücü elde ettik. Şimdi eğitim sonuçlarını ve canlı demoyu anlatması için sözü arkadaşıma bırakıyorum."

---

## 🗣️ BÖLÜM 2: Performans Sonuçları, Grad-CAM (XAI) ve Canlı Test Anlatımı
*(Konuşmacı Önerisi: 2. Öğrenci — Metehan | Streamlit **Sekme 2, Sekme 3 ve Sekme 4** üzerinden anlatılır)*

### 2.1. Streamlit Sekme 2 — Metrikler, Öğrenme Eğrileri ve Hata Matrisi
*(Streamlit'te **2️⃣ Eğitim Eğrileri & Performans Sonuçları** sekmesine tıklayın)*

> "Teşekkürler. İkinci sekmemizde Google Colab'dan çıkardığımız `metrics.json` verileriyle her iki modelin bağımsız test kümesi (416 görsel) üzerindeki sonuçlarını karşılaştırıyoruz:
>
> 1. **Performans Kıyaslaması:** Sıfırdan eğitilen Baseline CNN **%84,86** doğruluk ve **%89,08 F1-Skoru**nda kalırken, Transfer Learning kullandığımız **MobileNetV2 %97,36 Doğruluk, %97,45 Kesinlik (Precision), %98,53 Duyarlılık (Recall) ve %97,99 F1-Skoru**na ulaşmıştır. Doğrulukta **+12,5 puan**, kesinlikte ise **+13,2 puan** artış sağladık ve test kaybını (Loss) `0.36`'dan `0.062`'ye düşürdük.
> 2. **Öğrenme Eğrileri ve Overfitting Kontrolü (Aşağı kaydırın):** Kayıp ve doğruluk eğrilerimize baktığımızda, `Dropout(0.5)`, `Data Augmentation` ve ağırlık dondurma sayesinde eğitim (mavi) ve doğrulama (turuncu/yeşil) eğrilerinin birbirine paralel ilerlediğini, yani **aşırı öğrenme (overfitting) yaşanmadığını** görüyoruz. EarlyStopping mekanizmamız MobileNetV2'de en düşük doğrulama kaybını (`0.0604`) 15. Epoch'ta yakalayıp en iyi ağırlıkları korumuştur. İstersek buradaki butondan Baseline CNN'in eğrilerini de karşılaştırmalı görebiliyoruz (Baseline Epoch 13'te durmuştur).
> 3. **Karmaşıklık Matrisi — Confusion Matrix (Aşağı kaydırın):** Hava sahası güvenliğinde sayısal doğruluk kadar hatanın türü de önemlidir. 416 test görselinin 144'ü Kuş, 272'si Drone'dur.
>    - Baseline CNN gerçekte Kuş olan 144 görselin **48 tanesine yanlışlıkla Drone diyerek (False Positive)** çok fazla yanlış alarm üretmişti. MobileNetV2 bu yanlış alarmları **48'den 7'ye** düşürdü.
>    - Daha da kritiği, savunmada bir İHA'ya 'Kuş' deyip kaçırmak (**False Negative**) güvenlik zafiyetidir. MobileNetV2, 272 İHA'nın **268'ini yakalamış**, kaçırılan İHA sayısını da **15'ten 4'e** indirmiştir."

### 2.2. Streamlit Sekme 3 — Canlı Görsel Testi, Zorlu Koşul Simülatörü ve Grad-CAM (XAI)
*(Streamlit'te **3️⃣ Canlı Test & Açıklanabilirlik (Grad-CAM)** sekmesine tıklayın ve `Denemek için örnekler` klasöründen bir Drone ve bir Kuş fotoğrafı yükleyin)*

> "Üçüncü sekmemizde modelimizi daha önce hiç görmediği yeni görsellerle canlı test ediyor ve **Açıklanabilir Yapay Zeka (XAI)** analizini gerçekleştiriyoruz.
>
> - Örnek bir görüntü yüklediğimizde modelimiz milisaniyeler içinde Sigmoid olasılığını hesaplıyor. Sol menüdeki **Karar Eşiği (τ)** kaydırıcısı ile operasyonel doktrini canlı değiştirebiliyoruz: Eşiği düşürürsek maksimum güvenlik (yüksek Recall), yükseltirsek minimum yanlış alarm (yüksek Precision) moduna geçiyor.
> - Sağ üstteki **Zorlu Hava Koşulu Simülatörü** ile görüntünün üzerine canlı olarak **Sis/Pus, Gece Düşük Işık veya Sensör Gürültüsü** ekleyip modelimizin zorlu saha şartlarında bile kararını bozmadığını test edebiliyoruz.
> - **Grad-CAM Odak Analizi (Alt kısımdaki 3 görseli gösterin):** Derin öğrenme modellerinin 'kara kutu' olmaması için MobileNetV2'nin son evrişim katmanı (`out_relu`, `7x7x1280`) üzerinden `GradientTape` ile **Grad-CAM** ısı haritası ürettik. Ortadaki ve sağdaki ısı haritasında kırmızı bölgelerin gösterdiği gibi; modelimiz karar verirken arka plandaki gökyüzünü veya bulutları ezberlememiş, doğrudan **drone'un gövde ve pervane kollarına** (kuş görselinde ise kanat yapısına) odaklanmıştır."

### 2.3. Streamlit Sekme 4 — Canlı CCTV / Video Gözetleme (Kapanış Şovu)
*(Streamlit'te **4️⃣ Canlı CCTV / Video Gözetleme** sekmesine tıklayın, örnek bir YouTube linki veya `.mp4` videosu ile birkaç saniye taramayı başlatın)*

> "Son olarak 4. sekmemizde projemizi gerçek bir gözetleme istasyonuna dönüştürdük. Buraya bir YouTube videosu/canlı yayını, yerel CCTV kaydı veya doğrudan bilgisayar kamerasını bağlayabiliyoruz.
>
> Sistemimiz boş gökyüzünde sinir ağını çalıştırmayıp işlemciyi koruyor; gökyüzünde hareketli veya havada asılı duran (hover) bir cisim algıladığında hedefi kırpıp (**ROI**) modele gönderiyor. Ardışık kare onayından geçen bir İHA yakalandığında ekranda kırmızı alarm verip sağ taraftaki **Yakalanan Tehditler** günlüğüne saat damgası ve ekran görüntüsüyle otomatik kaydediyor.
>
> Bizi dinlediğiniz için teşekkür ederiz Hocam, sorularınız varsa yanıtlamaktan memnuniyet duyarız."

---

## 🧠 BÖLÜM 3: Soru–Cevap Hazırlık Rehberi (Bireysel Puan: 20 + 10 = 30 Puan!)

1. **"Projenizde neden Sigmoid aktivasyonu ve Binary Cross-Entropy kayıp fonksiyonu kullandınız? ReLU ne işe yarıyor?"**
   - **Cevap:** "Problemimiz Kuş (0) ve Drone (1) olmak üzere **ikili sınıflandırma (binary classification)** problemidir. Çıkış katmanında tek nöron kullandık ve **Sigmoid** fonksiyonu ağın ürettiği ham skoru `0 ile 1` arasında doğrudan 'Drone olma olasılığına' dönüştürüyor. **Binary Cross-Entropy** kayıp fonksiyonu ise özellikle model yüksek güvenle yanlış tahmin yaptığında logaritmik olarak büyük ceza üretir. Gizli katmanlarda ise doğrusal olmayan (non-linear) öznitelikleri öğrenebilmek ve derin katmanlarda türevlerin sıfırlanması olan **gradyan kaybolması (vanishing gradient)** problemini önlemek için **ReLU / ReLU6** kullandık."

2. **"Geri yayılım (Backpropagation) ve Adam optimizasyonu sizin modelinizde ağırlıkları nasıl güncelledi?"**
   - **Cevap:** "İleri yayılımda (forward pass) görsel ağdan geçip bir olasılık üretir ve Binary Cross-Entropy ile hata (loss) hesaplanır. **Geri yayılımda (backpropagation)** zincir kuralı (chain rule) kullanılarak hatanın ağırlıklara göre kısmi türevleri (gradyanları) sondan başa doğru hesaplanır. Biz MobileNetV2 omurgasını dondurduğumuz (`trainable=False`) için geri yayılım sadece son `Dense` sınıflandırma katmanındaki **1.281 ağırlığın** gradyanını günceller. **Adam** optimizasyon algoritması ise hem Momentum hem de RMSProp'u birleştirerek her parametre için öğrenme hızını (learning rate) adaptif olarak ayarlar ve hızlı yakınsama sağlar."

3. **"Aşırı öğrenmeyi (Overfitting) nasıl kontrol ettiniz ve olmadığını nereden anladınız?"**
   - **Cevap:** "Dört önlem aldık: (1) Sadece eğitim kümesinde çalışan **Data Augmentation**, (2) Önceden öğrenilmiş filtreleri koruyan **Transfer Learning ağırlık dondurma**, (3) Nöronların birbirine bağımlı ezber yapmasını önleyen **Dropout(0.5)** ve `Flatten` yerine **GlobalAveragePooling2D**, (4) Doğrulama kaybını izleyen **EarlyStopping (`patience=4`, `restore_best_weights=True`)**. Öğrenme eğrilerimizde Train Loss ve Validation Loss birbirinden ayrılmadan paralel düştüğü ve hiç görülmemiş bağımsız test setinde %97,36 başarı aldığımız için overfitting olmadığını kanıtladık."

4. **"Neden `Flatten` yerine `GlobalAveragePooling2D` tercih ettiniz?"**
   - **Cevap:** "MobileNetV2'nin son evrişim katmanı `7×7×1280` boyutunda çıkıyor. Eğer `Flatten` kullansaydık `62.720` boyutlu dev bir vektör oluşacaktı, bu da parametre sayısını patlatıp ezberlemeye (overfitting) yol açacaktı. `GlobalAveragePooling2D` her kanalın ortalamasını alarak boyutu `1.280`'e düşürdü ve uzamsal bilgiyi koruduğu için **Grad-CAM** ısı haritasını üretebilmemizi sağladı."

5. **"Grad-CAM tam olarak nasıl çalışıyor?"**
   - **Cevap:** "Tahmin skorunun son evrişim katmanındaki (`out_relu`, `7×7×1280`) öznitelik haritalarına göre gradyanını (`tf.GradientTape`) alıyoruz. Hangi kanal kararı ne kadar etkiliyorsa o ağırlıkla haritaları çarpıp topluyoruz ve ReLU'dan geçirip görüntü üzerine ısı haritası olarak bindiriyoruz. Böylece modelin gökyüzüne değil doğrudan hedef gövdesine baktığını doğruluyoruz."
