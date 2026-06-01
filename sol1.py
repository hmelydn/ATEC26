"""
================================================================================
GÖREV B - ÇÖP TOPLAMA | ÜST DÜZEY PLANLAMA ÇÖZÜMÜ
================================================================================

📦 ROBOT TANITIMI:
Bu kod, "Unitree B2" adlı dört ayaklı bir robotun (köpek gibi yürüyen) 
üzerine monte edilmiş "AgileX Piper" adlı bir robot kolunu kontrol eder.
- Toplam 20 eklem (DoF = Derece of Freedom / Hareket Serbestliği Derecesi)
  * 12 eklem bacaklarda (her bacakta 3 eklem × 4 bacak = 12)
  * 8 eklem kolda (omuz, dirsek, bilek ve parmaklar)
- Robot tamamen bacakları üzerinde hareket eder (tekerlek yok)

👥 TAKIM YAPISI:
- Bu dosya: PLANLAMA ekibi tarafından yazılmıştır (karar verme mekanizması)
- Takım arkadaşı: KOL KONTROLÜ kısmını yazacaktır (arm controller)

================================================================================
MAKALE BAŞLIĞI (Akademik çerçeve)
================================================================================
"HGCP: Hiyerarşik Açgözlü Toplama Planlaması ile Çevrimiçi Derinlik Tabanlı 
 Nesne Keşfi - Dört Ayaklı Robot Kolu Manipülasyonu için"

Bu, kullanılan yöntemin bilimsel adıdır. Anlamı:
- Hiyerarşik: Kararlar katman katman alınıyor (önce ne yapacağım, sonra nasıl yapacağım)
- Açgözlü: Her zaman en yakın nesneyi seç (uzun vadeli plan yok)
- Derinlik tabanlı: Sadece mesafe bilgisi kullan, renge bakma

================================================================================
MİMARİ (3 KATMAN, FARKLI HIZLARDA ÇALIŞIR)
================================================================================

KATMAN 1 — ALGILAMA (Saniyede 10 kez çalışır, her 5 kontrol adımında bir)
  📷 Kafa kamerası derinlik görüntüsü → 🎯 Nesne Konumlandırıcı → 🗺️ Çevrimiçi Nesne Haritası
  Açıklama: Robot kafasındaki kamerayla etrafına bakar, gördüğü nesnelerin yerlerini hesaplar
            ve bunları bir haritaya kaydeder.

KATMAN 2 — PLANLAMA (Saniyede 10 kez, yeni nesne veya durum değişince tetiklenir)
  🗺️ Nesne Haritası + 📍 robot konumu → ⚙️ Durum Makinesi → 🎯 hedef konum + 🤚 kol komutu
  Açıklama: Haritaya bakarak "şimdi hangi nesneye gideceğim?" ve "kolumu nasıl kullanacağım?"
            kararlarını verir.

KATMAN 3 — UYGULAMA (Saniyede 50 kez, her kontrol adımında çalışır)
  🎛️ Hız komutu [ileri hız, yan hız, dönüş hızı] → 🧠 Önceden eğitilmiş yapay zeka politikası
                                              → 🦵 bacak eklem hareketleri (12 eklem)
  🤚 Kol komutu sözlüğü → 👥 Takım arkadaşının kol kontrolcüsü → 🦾 kol eklem hareketleri (8 eklem)

================================================================================
NASIL ÇALIŞTIRILIR
================================================================================
python scripts/play_atec_task.py --task ATEC-TaskB-B2Piper --enable_cameras

Bu komut, simülasyon ortamını başlatır ve robotu göreve hazırlar.

================================================================================
TAKIM ARKADAŞI ARABİRİMİ (Kol kontrolünü yazacak kişinin kullanacağı arayüz)
================================================================================
Takım arkadaşının kontrolcüsü, her adımda 'self.arm_command' değişkenini okur:

  {'mode': 'IDLE'}                    → Kol boşta, hiçbir şey yapma, bekle
  {'mode': 'REACH', 'target_pos_w': np.array([x,y,z])}  → Kolu hedef konuma uzat
  {'mode': 'GRASP', 'target_pos_w': np.array([x,y,z]), 'obj_id': int}  → Nesneyi tut
  {'mode': 'HOLD'}                    → Tutuşu koru (nesneyi bırakma, olduğu gibi tut)
  {'mode': 'RELEASE'}                 → Parmakları aç, nesneyi bırak

Takım arkadaşı, kodun en altındaki '_get_arm_action()' fonksiyonunu dolduracak.
"""

# =================================================================================
# KÜTÜPHANE İTHALATLARI (Gereksinimler / Araçlar)
# =================================================================================

import os  # 🗂️ İşletim Sistemi araçları
# Bu kütüphane ile dosya ve klasör işlemleri yapılır.
# Örneğin: dosya yollarını birleştirme, dosya var mı yok mu kontrol etme.
# Bu kodda: Önceden eğitilmiş yapay zeka modelinin ('policy.pt') dosya yolunu bulmak için kullanılır.

import math  # 📐 Matematik kütüphanesi
# Bu kütüphane ile trigonometrik işlemler (sin, cos, tan), üstel işlemler, karekök vb. yapılır.
# Bu kodda: Açı hesaplamaları (sinüs, kosinüs), mesafe hesaplamaları (sqrt), pi sayısı (math.pi) kullanılır.

import numpy as np  # 🔢 NumPy (Numerical Python) - Sayısal hesaplamalar için
# Bu kütüphane, çok boyutlu diziler (array/matris) ve bunlar üzerinde hızlı matematiksel işlemler sağlar.
# Robotikte sürekli vektörler, matrisler ve koordinat dönüşümleri yapılır.
# Örneğin: np.array([1,2,3]) bir vektör oluşturur, np.dot() iki vektörün nokta çarpımını yapar.

import torch  # 🧠 PyTorch - Derin Öğrenme / Yapay Zeka kütüphanesi
# Bu kütüphane, yapay sinir ağları (neural networks) oluşturmak ve çalıştırmak için kullanılır.
# Bu kodda: Önceden eğitilmiş yürüme politikasını (policy.pt) yüklemek ve çalıştırmak için kullanılır.
# 'cuda' desteği varsa (NVIDIA ekran kartı) işlemleri GPU'da yaparak hızlandırır.

from typing import Any  # 📝 Tip belirteçleri (Tip ipuçları / Type hints)
# Bu, Python'a "bu değişken şu tipte olacak" diye ipucu vermek için kullanılır.
# Kodun daha okunabilir ve hataya dayanıklı olmasını sağlar. Çalışmayı etkilemez, sadece belgeleme amaçlıdır.


# =================================================================================
# BÖLÜM 1: GÖREV SABİTLERİ (Robotu çevreleyen dünyaya ait DEĞİŞMEYEN sayısal değerler)
# =================================================================================
# Bu değerler simülasyon ortamından veya gerçek dünya ölçümlerinden gelir.
# Neden sabit? Çünkü kamera aynı kamera, robot aynı robot, görev alanı aynı alan.
# Program çalışırken bu değerler asla değişmez.

# ---------------------------------------------------------------------------------
# KAMERANIN İÇ PARAMETRELERİ (Piksel → 3D koordinat dönüşümü için gerekli)
# ---------------------------------------------------------------------------------
# Bir derinlik kamerası, her piksel için "bu nokta benden şu kadar metre uzakta" der.
# Ama bu bilgi tek başına yeterli değildir. Bir pikselin (u,v) koordinatını (x,y,z)
# 3D noktasına çevirmek için kamera'nın "iç parametrelerine" ihtiyaç vardır.
# Bu parametreler: Odak mesafesi (focal length) ve görüntü merkezi (principal point).

# 📏 FX ve FY: Odak mesafesi (piksel cinsinden)
# Odak mesafesi, kameranın "ne kadar zoom yaptığını" belirler.
# Büyük odak mesafesi = daha dar görüş açısı (teleskop gibi) = daha uzaktaki nesneleri görebilir.
# Küçük odak mesafesi = daha geniş görüş açısı (balık gözü gibi) = daha fazla alan görür ama nesneler küçük görünür.
#
# Hesaplama: FX = (Odak uzaklığı_mm × Görüntü_genişliği_piksel) / Sensör_genişliği_mm
# Örnek: Odak = 24mm, Sensör = 20.955mm, Görüntü genişliği = 640 piksel
# FX = 24 × 640 / 20.955 ≈ 733.1 piksel
# Yani kameranın merkezinden 733 piksel ötedeki bir nokta, 1 metre uzaklıkta 1 metrelik bir nesneye karşılık gelir.

FX = FY = 24.0 * 640.0 / 20.955   # 🎯 Sonuç: yaklaşık 733.1 piksel
# FY = FX (genellikle kare piksellerde FX = FY, yani yatay ve dikey odak aynıdır)

# 📍 CX ve CY: Görüntü merkezi koordinatları (principal point)
# Bu nokta, kameranın tam önünü (optik ekseni) temsil eder.
# Genellikle görüntünün tam ortasıdır çünkü kamera sensörü merkezlenmiştir.
# 640×480 görüntüde merkez = (640/2, 480/2) = (320, 240)

CX, CY = 320.0, 240.0  # 🎯 Görüntünün merkez noktası

# ---------------------------------------------------------------------------------
# KAMERANIN ROBOT ÜZERİNDEKİ FİZİKSEL KONUMU (Robotun gövde merkezine göre)
# ---------------------------------------------------------------------------------
# Robotun gövdesinin merkezinden başlayarak, kameranın tam olarak nerede monte edildiğini söyler.
# Bu değerler metre cinsindendir.

CAM_POS_BODY = np.array([0.4216, 0.025, 0.062])
# Bu üç sayı sırasıyla [X, Y, Z] eksenlerindeki konumu gösterir.
# 
# X ekseni (0.4216 metre = 42.16 cm): Robotun ÖNÜNE doğru. 
#   Yani kamera gövde merkezinin 42 cm ilerisinde (robotun baş kısmında).
#   Robotun önü pozitif X yönüdür.
#
# Y ekseni (0.025 metre = 2.5 cm): Robotun SAĞINA doğru.
#   Robotun tam orta hattının 2.5 cm sağında. (Neredeyse tam merkez)
#   Robotun sağı pozitif Y yönüdür.
#
# Z ekseni (0.062 metre = 6.2 cm): Robotun YUKARISINA doğru.
#   Yani kamera robotun gövde merkezinden 6.2 cm yüksekte (baş hizasında).
#   Yukarı pozitif Z yönüdür.

CAM_PITCH_RAD = math.pi / 6  # 📐 Kamera eğim açısı = 30 derece
# math.pi = 3.14159... radyan = 180 derece
# math.pi / 6 = 3.14159 / 6 = 0.5236 radyan = 30 derece
#
# Bu açı, kameranın YATAY düzlemden ne kadar AŞAĞI baktığını gösterir.
# Neden 30 derece aşağı? 
# - Robot ileriye doğru yürürken yerdeki nesneleri görebilmek için
# - Kafa yukarıda olsaydı sadece uzağı görürdü, yakındaki nesneler gözden kaçardı
# - 30 derece, yer ile ufuk arasında iyi bir dengedir

# ---------------------------------------------------------------------------------
# GÖREV ALANI SINIRLARI (Nerede başlıyoruz, nereye gideceğiz, nesneler nerede)
# ---------------------------------------------------------------------------------

# 🤖 ROBOT BAŞLANGIÇ KONUMU
ROBOT_INIT_XY = np.array([-10.0, -10.0])
# Robot, görev başladığında tam olarak bu noktada duruyor.
# X = -10 metre (başlangıç noktasının 10 metre solunda)
# Y = -10 metre (başlangıç noktasının 10 metre arkasında)
# Neden negatif? Bu, simülasyonun koordinat sisteminden kaynaklanır.
# Düşünelim ki (0,0) noktası sahnenin merkezi olsun. Robot güneybatı köşesinde başlıyor.

# 🗑️ HEDEF KUTU KONUMU (Nesnelerin bırakılacağı yer)
TARGET_BIN_XY = np.array([-3.0, -10.0])
# X = -3 metre (başlangıç noktasına göre 7 metre sağda, çünkü -10'dan -3'e = +7 metre)
# Y = -10 metre (başlangıç noktasıyla aynı hizada)
# Yani robot başlangıçta hedef kutunun 7 metre solunda duruyor.
# Robot nesneleri topladıktan sonra bu kutuya getirip bırakacak.

# 📦 NESNELERİN BULUNABİLECEĞİ X KOORDİNAT ARALIĞI
OBJ_X_RANGE = (-15.0, -5.0)
# Bu bir demet (tuple): (minimum_x, maksimum_x)
# Nesneler X ekseninde -15 metre ile -5 metre arasında olabilir.
# Yani robotun başlangıç noktasına (-10) göre:
#   - En soldaki nesne: -15 (5 metre solda)
#   - En sağdaki nesne: -5 (5 metre sağda)
# Toplam X genişliği: 10 metre

# 📦 NESNELERİN BULUNABİLECEĞİ Y KOORDİNAT ARALIĞI
OBJ_Y_RANGE = (-15.0, -5.0)
# Nesneler Y ekseninde -15 metre ile -5 metre arasında olabilir.
# Robotun başlangıç noktasına (-10) göre:
#   - En arkadaki nesne: -15 (5 metre arkada)
#   - En öndeki nesne: -5 (5 metre önde)
# Toplam Y genişliği: 10 metre
#
# Toplam alan: 10m × 10m = 100 metrekare.
# Bu alanda rastgele konumlanmış nesneler var. Robot hepsini bulup toplayacak.

# ---------------------------------------------------------------------------------
# NAVİGASYON EŞİKLERİ (Robotun "ne zaman ne yapmalıyım" kararları için mesafe sınırları)
# ---------------------------------------------------------------------------------

# 🤚 TUTMA MESAFESİ (Grasp Distance)
GRASP_DIST = 0.40  # 0.40 metre = 40 santimetre
# Robot bir nesneye bu kadar yaklaştığında, kolunu uzatmaya başlar.
# Neden 40 cm? Robotun kol maksimum erişim mesafesi yaklaşık 50-60 cm'dir.
# 40 cm, kolun nesneye rahatça ulaşabileceği ama çok geç kalmadığı bir mesafedir.
# Robot 40 cm'ye gelince "Şimdi kolumu uzatayım" der.

# 📦 BIRAKMA MESAFESİ (Deposit Distance)
DEPOSIT_DIST = 0.90  # 0.90 metre = 90 santimetre
# Robot hedef kutuya bu kadar yaklaştığında, elindeki nesneyi bırakır.
# Neden 90 cm? Robotun kolunun tamamen açılmış haliyle kutuya uzanabileceği mesafe.
# Robot tam kutunun dibine girmek zorunda değil, 90 cm yeterli.

# 📏 MİNİMUM NESNE YÜKSEKLİĞİ (Minimum object height)
OBJ_H_MIN = 0.04  # 0.04 metre = 4 santimetre
# Bir noktanın nesne olarak kabul edilmesi için yerden en az bu kadar yüksekte olması gerekir.
# Neden? Zemin dümdüz değildir, küçük pürüzler, gölgeler veya sensör gürültüsü olabilir.
# 4 cm'den alçak noktalar muhtemelen zemindir veya hatadır, nesne değildir.

# 📏 MAKSİMUM NESNE YÜKSEKLİĞİ (Maximum object height)
OBJ_H_MAX = 0.45  # 0.45 metre = 45 santimetre
# Bir noktanın nesne olarak kabul edilmesi için yerden en fazla bu kadar yüksekte olması gerekir.
# Neden? Toplanacak nesneler (çöpler) belirli bir boyuttadır.
# 45 cm'den yüksek noktalar belki başka robotlar, duvarlar veya robotun tutamayacağı büyük nesnelerdir.

# ---------------------------------------------------------------------------------
# ZAMAN AYARLARI (Kontrol döngüsü ve kamera sıklığı)
# ---------------------------------------------------------------------------------

# ⏱️ KONTROL ZAMAN ADIMI (Control time step)
CTRL_DT = 0.02  # 0.02 saniye = 20 milisaniye
# Bu, robotun her 0.02 saniyede bir yeni bir kontrol hesaplaması yaptığı anlamına gelir.
# Frekans: 1 / 0.02 = 50 Hz (saniyede 50 kez)
# Neden bu kadar hızlı? Robot dengesini korumak için sürekli ayar yapması gerekir.
# İnsanlar saniyede ~10 kez tepki verebilir, robotlar 50-1000 kez yapabilir.

# 📷 KAMERA ARALIĞI (Camera interval)
CAM_INTERVAL = 5  # Her 5 kontrol adımında bir kamera okunur
# Her kontrol adımı = 0.02 saniye
# 5 kontrol adımı = 5 × 0.02 = 0.1 saniye = 100 milisaniye
# Yani kamera saniyede 10 kez (10 Hz) yeni görüntü alır.
# Neden her adımda kamera okumuyoruz? Görüntü işlemek çok yoğun bir işlemdir.
# Her adımda yapılsa bilgisayar yavaşlar. 10 Hz yeterlidir çünkü nesneler hızlı hareket etmez.


# =================================================================================
# MODÜL 1: ÇEVRİMİÇİ NESNE HARİTASI (ObjectMap)
# =================================================================================
# Bu sınıf, robotun "ben daha önce hangi nesneleri gördüm?" sorusuna cevap veren hafıza mekanizmasıdır.
# 
# 📌 TEMEL KAVRAMLAR:
# 
# 1. Nesne Kimliği (ID): Her nesneye benzersiz bir numara verilir (0, 1, 2, ...)
#    Bu sayede robot "şu nesneyi topladım" dediğinde hangisinden bahsettiğini biliriz.
#
# 2. Güven Puanı (Confidence): 0.0 ile 1.0 arasında bir sayı.
#    Robot bir nesneyi ilk gördüğünde çok emin değildir (puan=0.30).
#    Aynı nesneyi birkaç kez farklı açılardan görünce puan artar (her görüşte +0.10).
#    Puan 0.25'in altında olanlar "henüz emin değilim" demektir ve dikkate alınmaz.
#
# 3. Birleştirme (Merging): Aynı fiziksel nesneyi farklı zamanlarda gördüğümüzde,
#    bunları tek bir kayıtta birleştiririz. Eşik mesafesi 0.5 metre.
#    Örneğin bir kutunun ön yüzünü ve arka yüzünü farklı zamanlarda görsek bile,
#    aynı nesne olduğunu anlarız çünkü konumları birbirine 0.5 m'den yakındır.
#
# 4. Toplanmış Nesne (Done): Bir nesne başarıyla alınıp kutuya bırakıldığında,
#    "done = True" olarak işaretlenir. Artık bu nesne için uğraşmaya gerek yok.

class ObjectMap:
    """
    Nesne Haritası Sınıfı - Robotun uzun süreli hafızası
    
    Bu sınıf bir sözlük (dictionary) yapısı kullanır. Sözlük, her nesneyi bir anahtar (ID) ile saklar.
    
    Örnek veritabanı içeriği:
    {
        0: {'pos': array([-8.2, -9.5, 0.15]), 'conf': 0.70, 'done': False},
        1: {'pos': array([-6.1, -12.3, 0.15]), 'conf': 0.50, 'done': False},
        2: {'pos': array([-11.4, -7.8, 0.15]), 'conf': 0.90, 'done': True}   ← bu toplanmış
    }
    """

    # 🧩 SINIF DEĞİŞKENLERİ (Class variables - tüm nesneler için ortak)
    # Bu değişkenler, sınıfın her örneği (instance) için aynıdır.
    
    MERGE_RADIUS = 0.50  # 🔄 BİRLEŞTİRME YARIÇAPI: 0.50 metre = 50 santimetre
    # Eğer yeni bir algılama ile haritadaki bir nesne arasındaki mesafe 0.5 m'den küçükse,
    # bunlar AYNI fiziksel nesnedir. Yeni ölçüm eski kaydı günceller, yeni kayıt açılmaz.
    # Neden 0.5 m? Robot kolunun bir nesneyi tutabileceği maksimum mesafe düşünülerek ayarlanmıştır.
    # Ayrıca kamera hataları nedeniyle aynı nesne birkaç santimetre kaymış gibi görünebilir.
    
    MIN_CONFIDENCE = 0.25  # ⭐ MİNİMUM GÜVEN EŞİĞİ: 0.25
    # Güven puanı bu değerin altında olan nesneler "gerçek nesne" olarak KABUL EDİLMEZ.
    # Bu nesneler 'uncollected()' listesinde görünmez, robot onları toplamaya çalışmaz.
    # Neden? Robot bazen zemindeki gölgeyi, ışık yansımasını veya sensör gürültüsünü nesne sanabilir.
    # Bu eşik sayesinde yanlış pozitifler (false positives) filtrelenir.

    def __init__(self):
        """
        Yeni bir Nesne Haritası oluşturur.
        
        Bu metod, bir ObjectMap nesnesi yaratıldığında otomatik olarak çağrılır.
        Örneğin: benim_haritam = ObjectMap() yazdığımızda bu metod çalışır.
        """
        
        # 📂 NESNE VERİTABANI (Object database)
        # Python sözlüğü (dictionary): { anahtar : değer } şeklinde çalışır.
        # Anahtar = Nesne kimlik numarası (integer, 0, 1, 2, ...)
        # Değer = Başka bir sözlük, içinde 'pos', 'conf', 'done' alanları var.
        self._db: dict[int, dict] = {}
        # _db ismindeki alt çizgi (_) bu değişkenin "gizli" (private) olduğunu belirtir.
        # Yani bu sınıfın dışından doğrudan erişilmemelidir, metodlar aracılığıyla erişilir.
        # Bu, kodun daha güvenli ve düzenli olmasını sağlar.
        
        # 🔢 SONRAKİ NESNE KİMLİĞİ (Next object ID)
        self._next_id = 0
        # Yeni bir nesne eklendiğinde, bu numara onun kimliği olur.
        # Her eklemeden sonra bu sayı 1 artırılır.
        # Örnek: İlk eklenen nesne ID=0 alır, _next_id=1 olur.
        #        İkinci eklenen nesne ID=1 alır, _next_id=2 olur.
        # Bu sayede her nesneye benzersiz (unique) bir numara verilmiş olur.

    def update(self, world_positions: list) -> None:
        """
        Yeni nesne konumlarını haritaya ekler veya mevcut kayıtları günceller.
        
        🔄 NE YAPAR?
        Bu metod, ObjectLocalizer'dan gelen nesne konumları listesini alır.
        Listedeki her konum için:
          1. Bu konuma yakın bir nesne var mı diye bakar
          2. Varsa: O nesnenin konumunu ve güven puanını günceller
          3. Yoksa: Yeni bir nesne kaydı oluşturur
        
        📥 GİRDİ (parametre):
        world_positions : list
            Her biri [x, y, z] şeklinde 3 boyutlu dünya koordinatı olan bir liste.
            Örnek: [[-8.2, -9.5, 0.15], [-6.1, -12.3, 0.15], [-11.4, -7.8, 0.15]]
        
        📤 ÇIKTI (return): Hiçbir şey döndürmez (None). Sadece veritabanını günceller.
        """
        
        # 🔄 HER BİR NESNE KONUMU İÇİN DÖNGÜ
        # 'for' döngüsü, listedeki her bir eleman için içindeki kodu çalıştırır.
        for pos in world_positions:
            # pos değişkeni şu anda listemizdeki bir konumu tutuyor (örneğin [-8.2, -9.5, 0.15])
            
            # 📐 KONUMU NUMPY DİZİSİNE ÇEVİR
            # np.asarray() bir listeyi NumPy dizisine dönüştürür.
            # dtype=np.float64, 64-bit kayan nokta sayıları kullan demek (yüksek hassasiyet)
            # Neden NumPy? Çünkü vektör işlemleri (toplama, çıkarma, mesafe hesaplama) çok daha hızlıdır.
            pos = np.asarray(pos, dtype=np.float64)
            
            # 🔍 BU KONUMA YAKIN BİR NESNE VAR MI?
            # _find_match() metodu, sadece X ve Y koordinatlarına bakarak eşleşme arar.
            # pos[:2] = [X, Y] (ilk iki eleman). Z yüksekliğini şimdilik yok sayıyoruz.
            # Çünkü nesneler aynı X,Y'de farklı Z'de olamaz (üst üste duramazlar).
            matched = self._find_match(pos[:2])  # matched = eşleşen nesnenin ID'si veya None
            
            if matched is not None:  # ✅ EŞLEŞME BULUNDU: Bu nesneyi daha önce gördük
                # ÜSTEL HAREKETLİ ORTALAMA (Exponential Moving Average / EMA)
                # Bu, zaman içindeki ölçümleri yumuşatmak için kullanılan bir tekniktir.
                #
                # Neden basit ortalama kullanmıyoruz? Çünkü robot hareket ederken,
                # aynı nesneyi farklı açılardan görür ve konumu küçük sapmalar gösterebilir.
                # EMA, ESKİ bilgiyi daha fazla, YENİ bilgiyi daha az ağırlıklandırarak
                # ani sıçramaları önler ve daha kararlı bir tahmin sağlar.
                #
                # alpha = ÖĞRENME HIZI (learning rate). 0 ile 1 arasında bir sayı.
                # - alpha büyükse (0.9): Yeni ölçüme ÇOK güvenir, eskiyi hızlı unutur
                # - alpha küçükse (0.1): Yeni ölçüme AZ güvenir, eskiyi yavaş unutur
                # Burada alpha=0.30: yeni ölçüme %30, eski konuma %70 ağırlık veriyoruz.
                # Bu, robotumuz için iyi bir denge noktasıdır.
                alpha = 0.30
                
                # 📍 KONUM GÜNCELLEME FORMÜLÜ:
                # yeni_konum = (1 - α) × eski_konum + α × yeni_ölçüm
                # Örnek: eski=( -8.0, -9.5), yeni=(-8.2, -9.5), α=0.30
                # yeni = 0.70×(-8.0,-9.5) + 0.30×(-8.2,-9.5)
                #      = (-5.6, -6.65) + (-2.46, -2.85) = (-8.06, -9.50)
                # Görüldüğü gibi konum yeni ölçüme DOĞRU kaydı ama çok fazla değil.
                self._db[matched]['pos'] = (
                    (1 - alpha) * self._db[matched]['pos'] + alpha * pos
                )
                
                # ⭐ GÜVEN PUANI GÜNCELLEME
                # Her başarılı eşleşmede güven puanını 0.10 artır.
                # Ancak puan asla 1.00'i geçemez (min() fonksiyonu ile sınırlıyoruz).
                # Örnek: eski puan = 0.70 ise yeni puan = min(1.0, 0.80) = 0.80
                # Örnek: eski puan = 0.95 ise yeni puan = min(1.0, 1.05) = 1.00 (tepe yaptı)
                self._db[matched]['conf'] = min(1.0, self._db[matched]['conf'] + 0.10)
                
            else:  # 🆕 EŞLEŞME YOK: Bu YENİ bir nesne, daha önce hiç görülmemiş
                # 📝 YENİ KAYIT OLUŞTUR
                # self._next_id sıradaki kullanılabilir kimlik numarasıdır.
                # Örnek: _next_id = 3 ise, bu nesneye 3 numarasını veririz.
                self._db[self._next_id] = {
                    'pos': pos.copy(),      # 📍 Konum (copy() ile kopyasını al, orijinal değişmesin)
                    'conf': 0.30,           # ⭐ Başlangıç güveni: 0.30 (eşik 0.25'in biraz üstünde)
                    'done': False           # ❌ Henüz toplanmadı
                }
                # 🔢 SIRADAKİ KİMLİK NUMARASINI ARTIR
                # Böylece bir sonraki yeni nesneye bir sonraki numara verilir.
                # Örnek: _next_id=3 iken yeni nesne ekledik, şimdi _next_id=4 olur.
                self._next_id += 1

    def mark_done(self, obj_id: int) -> None:
        """
        ✅ Belirli bir nesneyi "toplanmış" olarak işaretler.
        
        Robot, bir nesneyi başarıyla alıp kutuya bıraktıktan sonra bu metodu çağırır.
        Artık bu nesne, 'uncollected()' listesinde görünmez ve robot onunla tekrar ilgilenmez.
        
        📥 GİRDİ:
        obj_id : int — Toplanan nesnenin kimlik numarası.
                     Örnek: 2 (haritadaki 2 numaralı nesne toplandı)
        
        📤 ÇIKTI: Yok (None)
        """
        # 🔍 Önce bu kimlik numarasının veritabanında olup olmadığını kontrol et
        if obj_id in self._db:  # 'in' operatörü, sözlükte bu anahtar var mı diye bakar
            # 📝 'done' bayrağını True yap (artık bu nesne bitti)
            self._db[obj_id]['done'] = True
            # True = İngilizce'de "doğru" veya "evet" anlamında. Burada "evet, toplandı" demek.

    def uncollected(self) -> list:
        """
        📋 Henüz TOPLANMAMIŞ ve yeterince GÜVENİLİR olan tüm nesnelerin listesini döndürür.
        
        Bu metod, robotun "Hangi nesnelerle hala ilgilenmeliyim?" sorusuna cevap verir.
        Filtreler:
          1. 'done' bayrağı False olanlar (henüz toplanmamış)
          2. 'conf' güven puanı MIN_CONFIDENCE (0.25) üzerinde olanlar (yeterince güvenilir)
        
        📤 ÇIKTI:
        List of tuples: Her biri (nesne_id, 3D_konum) şeklinde.
        Örnek: [(1, array([-8.2, -9.5, 0.15])), (3, array([-6.1, -12.3, 0.15]))]
        Eğer hiç uygun nesne yoksa boş liste [] döner.
        """
        # 🔄 LİSTE ANLAMA (List comprehension) - Python'da liste oluşturmanın kısa yolu
        # Normal yazım:
        #   sonuc = []
        #   for oid, o in self._db.items():
        #       if not o['done'] and o['conf'] >= self.MIN_CONFIDENCE:
        #           sonuc.append( (oid, o['pos']) )
        #   return sonuc
        #
        # List comprehension ile TEK SATIRDA yazıldı:
        return [
            (oid, o['pos'])                           # 📦 Her eleman bir (ID, konum) demeti
            for oid, o in self._db.items()           # 🔄 Veritabanındaki tüm nesneler için döngü
            if not o['done'] and o['conf'] >= self.MIN_CONFIDENCE  
            # Filtre: Toplanmamış OLMALI (not done) VE güven puanı eşiğin ÜZERİNDE olmalı
        ]

    def nearest_uncollected(self, robot_xy: np.ndarray):
        """
        🎯 Robota EN YAKIN olan, henüz toplanmamış nesneyi bulur.
        
        Bu metod "açgözlü" (greedy) bir yaklaşımdır çünkü her zaman EN YAKIN nesneyi seçer.
        Neden açgözlü? Robot, her adımda en yakınına gitmenin en iyi strateji olduğunu varsayar.
        Gerçek hayatta bazen önce uzaktaki gidip sonra yakındakini almak daha verimli olabilir,
        ama bu algoritma basit ve genellikle işe yarar.
        
        📥 GİRDİ:
        robot_xy : np.ndarray — Robotun şu anki (X, Y) konumu. Örnek: array([-9.5, -10.2])
        
        📤 ÇIKTI:
        (obj_id, pos) veya hiç nesne yoksa (None, None)
        Örnek: (1, array([-8.2, -9.5, 0.15]))
        """
        # 📋 Önce toplanacak tüm nesnelerin listesini al
        cands = self.uncollected()  # cands = candidates (adaylar)
        
        # ⚠️ Eğer liste boşsa (hiç toplanacak nesne yoksa)
        if not cands:  # Python'da boş liste False değeri taşır
            return None, None  # Hiçbir şey döndürme (None, None) iki tane None
        
        # 📏 EN YAKIN NESNEYİ BUL
        # 'min()' fonksiyonu, listedeki en küçük değere sahip elemanı bulur.
        # 'key' parametresi, "neye göre karşılaştıracağım"ı söyler.
        # lambda x: np.linalg.norm(x[1][:2] - robot_xy)
        #   x : listedeki bir eleman, örnek: (1, array([-8.2, -9.5, 0.15]))
        #   x[1] : ikinci eleman → konum dizisi array([-8.2, -9.5, 0.15])
        #   x[1][:2] : konumun ilk iki elemanı → X ve Y koordinatları
        #   robot_xy : robotun X,Y koordinatları
        #   np.linalg.norm( fark ) : Öklid mesafesini hesaplar √((x1-x2)² + (y1-y2)²)
        #
        # Örnek: robot_xy = [-9.5, -10.2]
        #   Nesne A: [-8.2, -9.5] → fark = [1.3, 0.7] → mesafe = √(1.69+0.49)=√2.18≈1.48
        #   Nesne B: [-11.0, -9.0] → fark = [-1.5, 1.2] → mesafe = √(2.25+1.44)=√3.69≈1.92
        #   Nesne C: [-6.1, -12.3] → fark = [3.4, -2.1] → mesafe = √(11.56+4.41)=√15.97≈4.00
        # min() en küçük mesafeli olanı seçer: Nesne A
        best = min(cands, key=lambda x: np.linalg.norm(x[1][:2] - robot_xy))
        
        return best  # 🏆 En yakın nesneyi (ID, konum) olarak döndür

    def pos_of(self, obj_id: int):
        """
        🔍 Belirli bir nesnenin 3 boyutlu konumunu sorgular.
        
        Robot, hedeflediği nesnenin tam koordinatlarını bilmek ister.
        Özellikle kolu uzatırken, nesnenin tam X, Y, Z konumuna ihtiyaç duyar.
        
        📥 GİRDİ:
        obj_id : int — Nesnenin kimlik numarası. Örnek: 1
        
        📤 ÇIKTI:
        Konum dizisi (3 elemanlı numpy array) veya nesne bulunamazsa None
        Örnek: array([-8.2, -9.5, 0.15])
        """
        # 📂 Veritabanından nesneyi çek
        o = self._db.get(obj_id)  # .get() metodu, anahtar yoksa None döndürür (hata vermez)
        
        # 🔄 Eğer nesne varsa konumunu, yoksa None döndür
        return o['pos'] if o else None
        # Bu satır şunun kısaltmasıdır:
        #   if o is not None:
        #       return o['pos']
        #   else:
        #       return None

    def __len__(self) -> int:
        """
        📊 Haritadaki TOPLANACAK NESNE SAYISINI döndürür.
        
        Bu özel metod (special method), Python'ın len() fonksiyonu çağrıldığında otomatik çalışır.
        Örneğin: kac_tane = len(obj_map) yazdığınızda bu metod çağrılır.
        
        📤 ÇIKTI: integer (tam sayı), örneğin 3 (henüz toplanmamış 3 nesne var)
        """
        # len(self.uncollected()) → uncollected() listesinin uzunluğu
        return len(self.uncollected())

    def _find_match(self, xy: np.ndarray):
        """
        🔎 İÇ METOD: Belirli bir (X,Y) noktasına yakın bir nesne var mı diye arar.
        
        Bu metod "gizli"dir (private) çünkü adı alt çizgi (_) ile başlıyor.
        Sadece bu sınıfın içindeki diğer metodlar tarafından çağrılmalıdır.
        Dışarıdan doğrudan erişilmemelidir (yine de erişilebilir ama önerilmez).
        
        📥 GİRDİ:
        xy : np.ndarray — 2 elemanlı dizi [X, Y] koordinatları
        
        📤 ÇIKTI:
        Eşleşen nesnenin ID'si (int) veya hiçbir şey bulunamazsa None
        
        🔍 NASIL ÇALIŞIR?
        Veritabanındaki tüm nesneleri dolaşır. Her biri için:
        1. Nesne henüz toplanmamış mı? (done = False)
        2. Nesnenin konumu ile aranan nokta arasındaki mesafe MERGE_RADIUS'tan (0.5m) küçük mü?
        Eğer her iki koşul da sağlanıyorsa, bu nesnenin ID'sini döndürür.
        """
        # 🔄 TÜM NESNELERİ DOLAŞ
        # self._db.items() → (anahtar, değer) demetleri üzerinde döngü
        # Örnek: (1, {'pos': array([...]), 'conf': 0.7, 'done': False})
        for oid, o in self._db.items():
            # 📏 MESAFEYİ HESAPLA (sadece X ve Y koordinatlarına bak)
            # o['pos'][:2] → nesnenin (X,Y) koordinatları
            # xy → aranan noktanın (X,Y) koordinatları
            # np.linalg.norm( vektör ) → vektörün uzunluğu (Öklid mesafesi)
            distance = np.linalg.norm(o['pos'][:2] - xy)
            
            # 🎯 KONTROL: Toplanmamış mı? VE Mesafe eşikten küçük mü?
            if not o['done'] and distance < self.MERGE_RADIUS:
                return oid  # ✅ Bu nesnenin ID'sini döndür
        
        # ❌ Hiçbir nesne eşleşmedi
        return None


# =================================================================================
# MODÜL 2: RGB-D NESNE KONUMLANDIRICI (ObjectLocalizer)
# =================================================================================
# Bu modülün görevi: Derinlik kamerası görüntüsünü al, içindeki nesnelerin 3 boyutlu
# dünya koordinatlarını (metre cinsinden) hesapla.
#
# 📷 RGB-D KAMERA NEDİR?
# RGB-D = Renk (RGB) + Derinlik (Depth)
# - RGB: Normal renkli görüntü (kırmızı, yeşil, mavi kanalları)
# - Depth: Her piksel için "bu nokta kameradan şu kadar metre uzakta" bilgisi
#
# Bu kod SADECE DERİNLİK bilgisini kullanır. Renge bakmaz. Neden?
# 1. Renk, ışık değişimlerinden etkilenir (akşam, gölge, parlaklık)
# 2. Nesneler her renkte olabilir (kırmızı kutu, mavi şişe, beyaz poşet)
# 3. Derinlik, her türlü yüzey için çalışır (daha güvenilir)
#
# 🔄 KOORDİNAT SİSTEMLERİ (ÖNEMLİ!)
# Bu kodda ÜÇ farklı koordinat sistemi var:
#
# 1. KAMERA KOORDİNAT SİSTEMİ (Camera Frame)
#    - Merkez: Kameranın optik merkezi (lens'in tam ortası)
#    - X ekseni: SAĞA doğru (pikseldeki u koordinatıyla ilgili)
#    - Y ekseni: AŞAĞI doğru (pikseldeki v koordinatıyla ilgili)
#    - Z ekseni: İLERİ doğru (kameranın baktığı yön)
#    - Bu sistem, derinlik görüntüsünden hesapladığımız ilk 3D noktalarıdır.
#
# 2. ROBOT GÖVDE KOORDİNAT SİSTEMİ (Body Frame)
#    - Merkez: Robotun gövdesinin tam merkezi (ağırlık merkezi)
#    - X ekseni: İLERİ (robotun burnuna doğru)
#    - Y ekseni: SAĞA (robotun sağ tarafına doğru)
#    - Z ekseni: YUKARI (gökyüzüne doğru)
#    - Kamera gövde üzerinde sabit olduğu için, kamera koordinatını buraya çeviririz.
#
# 3. DÜNYA KOORDİNAT SİSTEMİ (World Frame)
#    - Merkez: Sahnenin sabit bir referans noktası (örneğin (0,0) noktası)
#    - X ekseni: SAĞA doğru (Doğu yönü gibi düşün)
#    - Y ekseni: İLERİ doğru (Kuzey yönü gibi düşün)
#    - Z ekseni: YUKARI (yerden yükseklik)
#    - Robot hareket ederken, konumunu bu sistemde takip ederiz.
#
# 🔄 DÖNÜŞÜM ZİNCİRİ:
# Kamera Noktası → (dönüş + öteleme) → Gövde Noktası → (dönüş + öteleme) → Dünya Noktası

class ObjectLocalizer:
    """
    Nesne Konumlandırıcı Sınıfı
    
    Bu sınıfın temel işlevi: 2 boyutlu derinlik görüntüsünü alıp, 3 boyutlu dünya koordinatlarına çevirmek.
    
    📐 MATEMATİKSEL ARKA PLAN:
    
    Bir pikselin (u,v) ve derinlik değeri d (metre) verildiğinde, kameraya göre 3D konumu:
    
    x_camera = (u - CX) * d / FX
    y_camera = (v - CY) * d / FY
    z_camera = d
    
    Bu formülün anlamı:
    - (u - CX): Pikselin merkezden ne kadar sağda/solda olduğu (piksel cinsinden)
    - d / FX: Bu sapmanın kaç metreye karşılık geldiği (benzer üçgenler)
    - Çarpınca: kameraya göre sağ/sol mesafe (metre)
    
    Örnek: u=320 (tam merkez), CX=320 → u-CX=0 → x=0 (tam ortada)
    Örnek: u=400 (80 piksel sağda), d=2m, FX=733 → x=80×2/733≈0.218m (sağda 21.8 cm)
    """
    
    def __init__(self):
        """
        Konumlandırıcıyı başlat: Dönüşüm matrislerini hazırla.
        
        Bu metod, bir ObjectLocalizer nesnesi oluşturulduğunda otomatik çalışır.
        Tek yaptığı: Kamera → Gövde dönüşüm matrisini hesaplayıp saklamak.
        """
        
        # 📐 KAMERA → GÖVDE DÖNÜŞ MATRİSİ (3x3 rotasyon matrisi)
        # Kamera 30 derece aşağı baktığı için, bir noktanın koordinatları dönüştürülmelidir.
        # p = -CAM_PITCH_RAD : İşareti ters çeviriyoruz çünkü dönüş yönü önemli.
        # Neden negatif? Kamera AŞAĞI bakıyorsa (pozitif pitch), onu GÖVDE koordinatına çevirirken
        # YUKARI doğru döndürmemiz gerekir. Bu işaret değişikliği bunu sağlar.
        p = -CAM_PITCH_RAD  # p = -30 derece = -π/6 radyan ≈ -0.5236
        
        # Rotasyon matrisi (3x3)
        # Matematiksel olarak: Bir noktayı X-Z düzleminde p kadar döndürür.
        # 
        # [ cos(p)   0   sin(p) ]
        # [   0      1      0   ]
        # [ -sin(p)  0   cos(p) ]
        #
        # p negatif olduğu için sin(p) negatif olur, bu da doğru dönüş yönünü sağlar.
        self.R_cam2body = np.array([
            [ math.cos(p), 0, math.sin(p)],  # 1. satır: yeni X = eski X×cos(p) + eski Z×sin(p)
            [           0, 1,           0],  # 2. satır: yeni Y = eski Y (değişmez, çünkü yuvarlanma yok)
            [-math.sin(p), 0, math.cos(p)],  # 3. satır: yeni Z = -eski X×sin(p) + eski Z×cos(p)
        ], dtype=np.float32)
        # dtype=np.float32: 32-bit kayan nokta sayıları (yeterli hassasiyet, daha az bellek)
        
        # 📍 ÖTELEME VEKTÖRÜ (Translation vector)
        # Kamera, gövde merkezine göre belirli bir konumdadır (CAM_POS_BODY).
        # Bir noktanın gövde koordinatını bulmak için, döndürülmüş kamera koordinatına
        # bu vektörü EKLEMEMİZ gerekir.
        self.t_cam2body = CAM_POS_BODY.astype(np.float32)

    def detect(
        self,
        depth_hw: np.ndarray,   # [H, W] float32, depth in metres
        robot_xy: np.ndarray,   # [2] world position
        robot_z: float,         # metres above world ground
        robot_yaw: float,       # radians
        subsample: int = 4,     # pixel stride to keep cost low
    ) -> list:
        """
        🔍 Görüntüdeki nesneleri tespit et ve dünya konumlarını döndür.
        
        Bu metod, bu sınıfın en önemli metodudur. Adım adım:
        1. Derinlik görüntüsünden 3D noktalar oluştur
        2. Koordinat dönüşümleri yap (kamera → gövde → dünya)
        3. Yükseklik filtresi uygula (sadece nesne yüksekliğindeki noktalar)
        4. Alan filtresi uygula (sadece görev alanı içindeki noktalar)
        5. Noktaları kümele (clustering) → her küme bir nesne
        6. Her kümenin merkezini döndür
        
        📥 GİRDİLER:
        depth_hw   : Derinlik görüntüsü (2D dizi). Örnek: shape=(480, 640)
                     Her hücrede o pikselin kameraya uzaklığı (metre cinsinden)
        robot_xy   : Robotun dünyadaki (X,Y) konumu. Örnek: array([-9.5, -10.2])
        robot_z    : Robot gövdesinin yerden yüksekliği (sabit: 0.68 metre)
        robot_yaw  : Robotun dönüş açısı (radyan). 0 = dümdüz ileri bakıyor.
                     Pozitif = saat yönünün tersine dönüş (sola dönüş)
        subsample  : Hızlandırma için her N pikselde bir işlem yap.
                     subsample=4 → her 4. piksel, toplam 16 kat daha az işlem!
        
        📤 ÇIKTI:
        List of 3D points: [[x1,y1,z1], [x2,y2,z2], ...] metre cinsinden
        """
        
        # 📐 GÖRÜNTÜ BOYUTLARINI AL
        H, W = depth_hw.shape[:2]  # H = Height (yükseklik, 480), W = Width (genişlik, 640)
        
        # ========== 1️⃣ ADIM: DERİNLİK PİKSELLERİNİ 3D KAMERA KOORDİNATINA DÖNÜŞTÜR ==========
        # Neden subsample kullanıyoruz? 480×640 = 307,200 piksel var.
        # Her piksel için işlem yapmak çok yavaş olur. Her 4. pikseli alırsak:
        # (480/4) × (640/4) = 120 × 160 = 19,200 piksel → 16 kat daha az işlem!
        # Nesne tespiti için bu yeterlidir çünkü nesneler birden fazla piksel kaplar.
        
        # 🔢 SUB-SAMPLE GRID OLUŞTUR
        # np.mgrid[0:H:subsample, 0:W:subsample]
        # Bu komut, belirtilen aralıklarda bir "ızgara" (grid) oluşturur.
        # Örnek: H=10, subsample=2 → [0,2,4,6,8] şeklinde değerler üretir.
        vs, us = np.mgrid[0:H:subsample, 0:W:subsample]
        # vs : dikey koordinatlar (v değerleri) → shape=(120, 160)
        # us : yatay koordinatlar (u değerleri) → shape=(120, 160)
        
        # 📏 DERİNLİK DEĞERLERİNİ DÜZ DİZİYE ÇEVİR
        # .ravel() metodu, çok boyutlu diziyi TEK boyutlu diziye dönüştürür.
        # Örnek: 120×160 = 19,200 elemanlı bir dizi elde ederiz.
        d = depth_hw[vs, us].astype(np.float32).ravel()  # derinlik değerleri (metre)
        u = us.ravel().astype(np.float32)               # U koordinatları (0..639)
        v = vs.ravel().astype(np.float32)               # V koordinatları (0..479)
        
        # 🚫 GEÇERSİZ DERİNLİKLERİ FİLTRELE
        # Derinlik kamerası bazı noktaları ölçemez (çok uzak, çok yakın, yansıma yok, vs.)
        # Geçerli derinlik aralığı: 0.10 metre (10 cm) ile 3.50 metre (350 cm) arası
        # - 10 cm'den yakın: kamera odağının dışında, ölçemez
        # - 350 cm'den uzak: görev alanımızın sınırları dışında, umursamıyoruz
        valid = (d > 0.10) & (d < 3.50)  # & = AND (ve) operatörü, iki koşul da doğru olmalı
        # valid artık True/False değerlerinden oluşan bir dizi (mask)
        
        # Sadece geçerli olan noktaları al
        d, u, v = d[valid], u[valid], v[valid]
        
        # Eğer hiç geçerli nokta yoksa, boş liste döndür
        if len(d) == 0:
            return []
        
        # 📐 KAMERA KOORDİNATINDA 3D NOKTA HESAPLAMA (önemli formül!)
        # Bir pikselin (u,v) ve derinlik d (metre) bilgisinden kameraya göre 3D konum:
        #
        # x_c = (u - CX) * d / FX     # sağa/sola mesafe (metre)
        # y_c = (v - CY) * d / FY     # aşağı/yukarı mesafe (metre)
        # z_c = d                     # ileri mesafe (metre)
        #
        # Bu formül NEREDEN GELİYOR? Benzer üçgenlerden:
        # (x_c) / (u - CX) = d / FX   →  x_c = (u - CX) * d / FX
        # Benzer şekilde Y için de aynı.
        
        x_c = (u - CX) * d / FX   # X: sağ/sol (sağa doğru pozitif)
        y_c = (v - CY) * d / FY   # Y: aşağı/yukarı (aşağı doğru pozitif - kamerada öyle!)
        z_c = d                   # Z: ileri (kameranın baktığı yön)
        
        # 📦 Noktaları tek bir dizide birleştir: her satır bir noktanın (x,y,z) koordinatları
        # np.stack() birden fazla diziyi yan yana birleştirir
        # axis=1: her bir noktanın koordinatları aynı satırda olacak şekilde birleştir
        # Sonuç: pts_c.shape = (N, 3)  → N tane nokta, her biri 3 koordinat
        pts_c = np.stack([x_c, y_c, z_c], axis=1)   # N x 3
        
        # ========== 2️⃣ ADIM: KAMERA KOORDİNATI → ROBOT GÖVDE KOORDİNATI ==========
        # Şimdi kameraya göre hesapladığımız noktaları, robotun gövdesine göre koordinatlara çeviriyoruz.
        #
        # Dönüşüm formülü: pts_body = R × pts_camera + t
        # Burada:
        # - R : rotasyon matrisi (3x3) - kamera eğikliğini düzeltir
        # - t : öteleme vektörü (3x1) - kameranın gövdedeki konumunu ekler
        #
        # pts_c @ self.R_cam2body.T : matris çarpımı (nokta × matris)
        # @ = matris çarpımı operatörü
        # .T = transpose (devrik) - matrisin satır ve sütunlarını yer değiştirir
        pts_b = pts_c @ self.R_cam2body.T + self.t_cam2body   # N x 3
        
        # ========== 3️⃣ ADIM: ROBOT GÖVDE KOORDİNATI → DÜNYA KOORDİNATI ==========
        # Robot dünyada bir konumda (robot_xy) ve bir dönüş açısında (robot_yaw).
        # Bir noktanın gövde koordinatını dünya koordinatına çevirmek için:
        # 1. Önce gövde noktasını robotun dönüşü kadar DÖNDÜR
        # 2. Sonra robotun konumunu EKLE
        
        # 📐 Robot yaw açısının sinüs ve kosinüsünü hesapla
        # robot_yaw = robotun dönüş açısı (radyan)
        # cos = kosinüs, sin = sinüs
        cy = math.cos(robot_yaw)  # kosinüs
        sy = math.sin(robot_yaw)  # sinüs
        
        # 🔄 GÖVDE → DÜNYA ROTASYON MATRİSİ (2 boyutlu dönüş için, Z ekseni etrafında)
        # Robot sadece YAW (yön) etrafında döner, eğilmez (pitch) veya yuvarlanmaz (roll).
        # Bu nedenle dönüş matrisi sadece X-Y düzleminde dönüş yapar.
        # 
        # [ cos(θ)  -sin(θ)   0 ]
        # [ sin(θ)   cos(θ)   0 ]
        # [   0        0      1 ]
        #
        # Bu matris, bir noktayı Z ekseni etrafında θ kadar döndürür.
        R_b2w = np.array([
            [cy, -sy, 0],   # 1. satır: yeni X = eski X×cos - eski Y×sin
            [sy,  cy, 0],   # 2. satır: yeni Y = eski X×sin + eski Y×cos
            [ 0,   0, 1]    # 3. satır: Z değişmez
        ], np.float32)
        
        # 📍 Robotun dünyadaki 3D konumu (X, Y, Z)
        robot_pos_w = np.array([robot_xy[0], robot_xy[1], robot_z], np.float32)
        
        # 🔄 DÖNÜŞÜMÜ UYGULA: önce döndür, sonra ötele
        # pts_b @ R_b2w.T : noktaları döndür
        # + robot_pos_w   : robotun konumunu ekle
        pts_w = pts_b @ R_b2w.T + robot_pos_w   # N x 3
        
        # ========== 4️⃣ ADIM: YÜKSEKLİK FİLTRESİ (Sadece nesne yüksekliğindeki noktalar) ==========
        # Bir noktanın nesneye ait olabilmesi için yerden yüksekliği 
        # OBJ_H_MIN (4 cm) ile OBJ_H_MAX (45 cm) ARASINDA olmalıdır.
        # Yerden yükseklik = noktanın Z koordinatı (dünya Z ekseni yukarıyı gösterir)
        height = pts_w[:, 2]  # 3D noktaların Z (dikey) koordinatlarını al
        
        # 📏 Yükseklik koşulu: (height > min) VE (height < max)
        obj_mask = (height > OBJ_H_MIN) & (height < OBJ_H_MAX)
        # obj_mask = True/False dizisi, True olan noktalar nesne olabilir
        
        # Sadece bu koşulu sağlayan noktaları al
        pts_obj = pts_w[obj_mask]
        
        # Eğer hiç uygun yükseklikte nokta yoksa, boş liste döndür
        if len(pts_obj) == 0:
            return []
        
        # ========== 5️⃣ ADIM: ALAN FİLTRESİ (Sadece görev alanı içindeki noktalar) ==========
        # Nesneler sadece belirli bir alanda (OBJ_X_RANGE, OBJ_Y_RANGE) olabilir.
        # Alanın dışındaki noktalar ya başka robotlar, duvarlar veya sensör hatasıdır.
        # Margin (1.0 metre) ekliyoruz çünkü nesneler tam sınırda da olabilir.
        
        in_x = (pts_obj[:, 0] > OBJ_X_RANGE[0] - 1.0) & (pts_obj[:, 0] < OBJ_X_RANGE[1] + 1.0)
        # OBJ_X_RANGE[0] - 1.0 = -15 - 1 = -16 metre (min sınır)
        # OBJ_X_RANGE[1] + 1.0 = -5 + 1 = -4 metre (max sınır)
        
        in_y = (pts_obj[:, 1] > OBJ_Y_RANGE[0] - 1.0) & (pts_obj[:, 1] < OBJ_Y_RANGE[1] + 1.0)
        # Y ekseni için de aynı: -16 ile -4 arası
        
        # Sadece alan içindeki noktaları al
        pts_obj = pts_obj[in_x & in_y]  # & = AND: hem X hem Y koşulları sağlanmalı
        
        if len(pts_obj) == 0:
            return []
        
        # ========== 6️⃣ ADIM: KÜMELEME (CLUSTERING) ==========
        # Şimdi elimizde bir sürü nokta var (örneğin 500 nokta).
        # Aynı fiziksel nesneye ait noktalar birbirine yakın olacaktır.
        # Kümeleme algoritması, bu noktaları gruplara ayırır ve her grubun merkezini bulur.
        # Her merkez = bir nesnenin konumu.
        
        # _cluster metodu (aşağıda tanımlı) şu parametreleri alır:
        # - pts_obj: noktalarımız
        # - cluster_r=0.25: 25 cm yarıçap içindeki noktalar aynı küme sayılır
        # - min_pts=3: bir küme sayılabilmesi için en az 3 nokta içermeli
        return self._cluster(pts_obj, cluster_r=0.25, min_pts=3)

    @staticmethod
    def _cluster(pts: np.ndarray, cluster_r: float, min_pts: int) -> list:
        """
        📦 İÇ METOD: Noktaları kümeler (gruplar) ve her kümenin merkezini döndürür.
        
        Bu metod "statik metod" (static method) olarak işaretlenmiştir.
        Statik metod, sınıfın bir örneğine (instance) ihtiyaç duymaz.
        Yani ObjectLocalizer._cluster(...) şeklinde sınıf adıyla çağrılabilir.
        
        🔍 ALGORİTMA (Açgözlü Kümeleme / Greedy Clustering):
        1. Tüm noktaları "ziyaret edilmemiş" olarak işaretle
        2. Her ziyaret edilmemiş nokta için:
           a. Bu noktaya cluster_r mesafesinden daha yakın olan tüm noktaları bul
           b. Eğer bu noktaların sayısı min_pts'ten fazlaysa, bir küme oluştur
           c. Bu noktaların hepsini "ziyaret edilmiş" olarak işaretle
           d. Kümenin merkezini (tüm noktaların ortalamasını) hesapla
        3. Tüm kümelerin merkezlerini döndür
        
        📥 GİRDİ:
        pts       : Noktalar dizisi (N x 3)
        cluster_r : Küme yarıçapı (metre)
        min_pts   : Bir küme için minimum nokta sayısı
        
        📤 ÇIKTI:
        Merkez noktaları listesi [[x1,y1,z1], [x2,y2,z2], ...]
        """
        
        # 📋 ZİYARET EDİLDİ Mİ? (visited)
        # Her nokta için bir boolean (True/False) değeri tutan bir dizi oluştur.
        # Başlangıçta hepsi False (ziyaret edilmemiş).
        visited = np.zeros(len(pts), dtype=bool)  # dtype=bool: True/False değerleri
        
        centers = []  # 🎯 Kümelerin merkezlerini toplayacağımız liste
        
        # 🔄 TÜM NOKTA İNDEKSLERİ İÇİN DÖNGÜ
        # range(len(pts)) → 0, 1, 2, ..., N-1
        for i in range(len(pts)):
            # Eğer bu nokta daha önce ziyaret edildiyse (başka bir kümeye dahilse) atla
            if visited[i]:
                continue  # continue: bu döngü adımını atla, sonrakine geç
            
            # 📏 BU NOKTAYA OLAN TÜM MESAFELERİ HESAPLA
            # pts[:, :2] : tüm noktaların sadece X ve Y koordinatları (3D'nin ilk 2 boyutu)
            # pts[i, :2] : mevcut noktanın X,Y koordinatları
            # np.linalg.norm(..., axis=1) : her nokta için mesafe hesapla
            # axis=1: satırlar üzerinde işlem yap (her satır bir nokta)
            dists = np.linalg.norm(pts[:, :2] - pts[i, :2], axis=1)
            
            # 🎯 MESAFESİ cluster_r'den KÜÇÜK olan noktaları bul
            # dists < cluster_r → True/False dizisi
            members = dists < cluster_r
            
            # 📊 KAÇ TANE ÜYE VAR?
            # members.sum() : True olan elemanların sayısını verir (True=1, False=0)
            if members.sum() >= min_pts:  # Eğer yeterli sayıda üye varsa...
                # ✅ BU BİR KÜME! Tüm üyeleri ziyaret edilmiş olarak işaretle
                visited[members] = True
                
                # 🧮 KÜMENİN MERKEZİNİ HESAPLA (tüm noktaların ortalaması)
                # pts[members] : kümedeki tüm noktalar
                # .mean(axis=0) : her koordinat ekseni için ortalama al (axis=0 = sütunlar)
                # Örnek: noktalar = [[1,2,3], [2,3,4], [3,4,5]]
                #        ortalama = [(1+2+3)/3, (2+3+4)/3, (3+4+5)/3] = [2, 3, 4]
                c = pts[members].mean(axis=0).copy()  # .copy() ile kopyasını al
                
                # 🎯 YÜKSEKLİĞİ SABİT BİR DEĞERE ATA (0.15 metre = 15 cm)
                # Neden? Çünkü kümeleme sırasında hesaplanan ortalama yükseklik,
                # nesnenin farklı yüzeylerinden gelen noktalar nedeniyle yanlış olabilir.
                # Örneğin bir kutunun üst yüzeyi 20 cm, yan yüzeyi 10 cm olabilir.
                # Ortalamasını almak yerine, tipik bir nesne yüksekliği olan 15 cm atıyoruz.
                c[2] = 0.15  # 0.15 metre = 15 santimetre
                
                # Küme merkezini listeye ekle
                centers.append(c)
        
        # Tüm merkezleri döndür
        return centers


# =================================================================================
# MODÜL 3: NAVİGASYON KONTROLÖRÜ (NavigationController)
# =================================================================================
# Bu modül, robotun bir hedefe (X,Y) nasıl gideceğini hesaplar.
# Girdi: Robotun şu anki konumu ve yönü + hedef konum
# Çıktı: [vx, vy, omega_z] hız komutu (body frame - robotun kendine göre)
#
# 📌 HIZ KOMUTU BİLEŞENLERİ:
# vx (ileri hız): Pozitif = ileri, Negatif = geri (metre/saniye)
# vy (yan hız): Pozitif = sola, Negatif = sağa (genelde 0 kullanılır)
# omega_z (dönüş hızı): Pozitif = sola dön, Negatif = sağa dön (radyan/saniye)
#
# 🧠 STRATEJİ: Önce DÖN, sonra İLERİ
# Bu strateji, dört ayaklı robotlar için idealdir çünkü:
# 1. Robot yürürken dönmek zordur (dengesini kaybedebilir)
# 2. Önce tam hedefe dönüp, sonra dümdüz ilerlemek daha kararlıdır
# 3. Yanlamasına kayma (lateral slip) önlenir

class NavigationController:
    """
    Navigasyon Kontrolcüsü - Robotun gitmesi gereken hızı hesaplar
    
    Bu sınıf bir "PID kontrolcü"nün basitleştirilmiş halidir.
    P = Proportional (Oransal): Hata ne kadar büyükse, müdahale o kadar büyük
    
    Hata: Hedef ile şu anki durum arasındaki fark
    - Açı hatası (yaw_error): Hedef yön - Şu anki yön
    - Mesafe hatası (distance): Hedef konum - Şu anki konum
    """
    
    # 🦾 SINIF SABİTLERİ (Class constants - tüm kontrolcüler için aynı)
    
    VX_MAX = 0.80   # 🏃 MAKSİMUM İLERİ HIZ: 0.80 metre/saniye (yaklaşık 2.9 km/saat)
    # Bu, robotun yürüyebileceği maksimum hızdır. Daha hızlı giderse dengesini kaybedebilir.
    # İnsan yürüme hızı yaklaşık 1.4 m/s (5 km/saat). Robot biraz daha yavaş.
    
    OMG_MAX = 1.00  # 🔄 MAKSİMUM DÖNÜŞ HIZI: 1.00 radyan/saniye (≈57 derece/saniye)
    # Robot saniyede 57 derece dönebilir. Bu oldukça hızlıdır.
    # Tam tur (360°) dönmesi ~6.3 saniye sürer.
    
    KP_ANG = 2.20   # 🎯 AÇI PROPORSiYONEL KAZANCI (Proportional gain for angle)
    # Bu sayı, açı hatasının ne kadar güçlü bir dönüş komutuna dönüşeceğini belirler.
    # Formül: omega = KP_ANG × yaw_error
    # Örnek: yaw_error = 0.5 radyan (~29°) ise omega = 2.20 × 0.5 = 1.10 rad/s
    # Ama OMG_MAX ile sınırlı olduğu için omega = 1.00 rad/s olur.
    # Büyük KP_ANG = robot hedefe daha hızlı döner, ancak aşım (overshoot) yapabilir.
    
    KP_LIN = 0.90   # 🏃 İLERİ HIZ PROPORSiYONEL KAZANCI
    # Formül: vx = KP_LIN × distance (ancak baş yönü düzgünse)
    # Örnek: distance = 1.0 metre ise vx = 0.90 × 1.0 = 0.90 m/s
    # VX_MAX ile sınırlı: 0.80 m/s olur.
    
    HEADING_GATE = math.pi / 3  # 🚪 BAŞ YÖNÜ KAPISI: π/3 radyan = 60 derece
    # Eğer |yaw_error| < 60° ise robot ileri gidebilir.
    # Eğer |yaw_error| ≥ 60° ise robot sadece döner, ilerlemez.
    # Bu, robotun hedefe yanlamasına gitmesini engeller.

    def compute(
        self,
        robot_xy: np.ndarray,
        robot_yaw: float,
        target_xy: np.ndarray,
        slowdown_dist: float = 1.2,
    ) -> list:
        """
        🎯 Hedefe gitmek için gereken hız komutunu hesapla
        
        📥 GİRDİLER:
        robot_xy      : Robotun (X,Y) konumu (dünya koordinatında)
        robot_yaw     : Robotun yönü (radyan, 0 = doğu/ileri)
        target_xy     : Hedef konum (X,Y)
        slowdown_dist : Yavaşlama mesafesi (metre) - Hedefe yaklaşırken hız azalır
        
        📤 ÇIKTI:
        [vx, vy, omega_z]  (body frame - robotun kendine göre)
        vx: ileri hız (m/s), pozitif = ileri
        vy: yan hız (m/s), bu kodda her zaman 0 (robot yan yürümez)
        omega_z: dönüş hızı (rad/s), pozitif = sola dön
        """
        
        # 📏 HEDEFE OLAN MESAFEYİ VE YÖNÜ HESAPLA
        # Hedef ve robot arasındaki fark vektörü
        dx = target_xy[0] - robot_xy[0]  # X eksenindeki fark
        dy = target_xy[1] - robot_xy[1]  # Y eksenindeki fark
        
        # 📏 ÖKLİD MESAFESİ (Pisagor teoremi): distance = √(dx² + dy²)
        dist = math.sqrt(dx * dx + dy * dy)
        
        # ✅ EĞER ÇOK YAKINSAK, DUR
        # Mesafe 5 cm'den küçükse, robot zaten hedefe varmış demektir.
        # Durma komutu gönder: ilerleme (0), dönme (0)
        if dist < 0.05:
            return [0.0, 0.0, 0.0]
        
        # 🧭 HEDEF YÖN AÇISINI HESAPLA
        # math.atan2(dy, dx) : y/x'in arktanjantını hesaplar.
        # atan2, dx ve dy'nin işaretlerine bakarak DOĞRU kadranı bulur.
        # atan2(dy, dx) = arctan(dy/dx) ama hangi kadran olduğunu bilir.
        # Örnek: dx=1, dy=1 → 45°
        # Örnek: dx=-1, dy=1 → 135°
        # Örnek: dx=-1, dy=-1 → -135° (veya 225°)
        # Sonuç: -π ile +π arasında bir açı (radyan)
        desired_yaw = math.atan2(dy, dx)
        
        # 📐 YÖN HATASINI HESAPLA (istenen açı - mevcut açı)
        yaw_err = desired_yaw - robot_yaw
        
        # 🔄 AÇIYI NORMALİZE ET ( -π ile +π arasına getir)
        # Neden normalizasyon gerekli? Açılar daireseldir.
        # 350° ile 10° arasındaki fark 340° değil, 20°'dir (kısa yol).
        # Aynı şey radyan için de geçerli.
        #
        # Normalizasyon formülü:
        # yaw_err = (yaw_err + π) mod (2π) - π
        # 
        # Örnek: yaw_err = 350° (6.108 rad) ise 10° (0.174 rad) olmalı.
        # (6.108 + 3.141) = 9.249, mod(2π=6.283) = 2.966, -3.141 = -0.175 rad
        # (Bu -10° eder, fark işaret farkı önemli değil)
        yaw_err = (yaw_err + math.pi) % (2 * math.pi) - math.pi
        
        # 🔄 DÖNÜŞ HIZINI HESAPLA (oransal kontrol - P controller)
        # omega = KP_ANG × açı_hatası
        omega_raw = self.KP_ANG * yaw_err
        
        # ⚡ DÖNÜŞ HIZINI SINIRLANDIR (clamp)
        # np.clip(x, min, max) : x'i min-max arasına sıkıştırır
        omega = float(np.clip(omega_raw, -self.OMG_MAX, self.OMG_MAX))
        
        # 🚦 BAŞ YÖNÜ KONTROLÜ: Yeterince döndük mü?
        # Eğer |yaw_error| < HEADING_GATE (60°) ise ileri gidebiliriz
        heading_ok = abs(yaw_err) < self.HEADING_GATE
        
        # 📉 YAVAŞLAMA ÖLÇEĞİ (Hedefe yaklaşırken hız azalsın)
        # speed_scale = min(1.0, distance / slowdown_dist)
        # - Uzakta (dist > slowdown_dist): speed_scale = 1.0 (tam hız)
        # - Yakında (dist < slowdown_dist): speed_scale = dist/slowdown_dist
        #   Örnek: dist=0.4, slowdown_dist=1.2 → speed_scale=0.4/1.2=0.33 (yavaş)
        # - Çok yakında (dist≈0): speed_scale≈0 (dur)
        speed_scale = min(1.0, dist / max(slowdown_dist, 0.01))
        # max(slowdown_dist, 0.01): sıfıra bölmeyi önlemek için
        
        # 🏃 İLERİ HIZI HESAPLA (sadece baş yönü doğruysa)
        if heading_ok:
            # vx = KP_LIN × mesafe × yavaşlama_ölçeği
            vx_raw = self.KP_LIN * dist * speed_scale
        else:
            vx_raw = 0.0  # Baş yönü yanlışken ilerleme, sadece dön
        
        # ⚡ İLERİ HIZI SINIRLANDIR
        vx = float(np.clip(vx_raw, 0.0, self.VX_MAX))  # vx asla negatif olmaz (geri gitme)
        
        # 📤 ÇIKTI: [ileri_hız, yan_hız=0, dönüş_hızı]
        return [vx, 0.0, omega]


# =================================================================================
# MODÜL 4: TOPLAMA DURUM MAKİNESİ (CollectionStateMachine)
# =================================================================================
# Bu modül, robotun "Üst düzeyde ne yapmalıyım?" kararını verir.
# 
# 🧠 DURUM MAKİNESİ NEDİR?
# Bir sistemin farklı "durumlarda" (states) olabileceğini ve bu durumlar arasında
# belirli "geçiş koşulları" (transition conditions) ile hareket ettiğini belirten bir modeldir.
#
# Bu robotun 4 durumu vardır:
#
# 1. KEŞFET (EXPLORE)
#    - Ne zaman? Henüz yeterli nesne bulamadıysak (3'ten az)
#    - Ne yapar? Önceden planlanmış bir "serpantin" (yılan gibi) yol boyunca dolaşır
#    - Nereye geçer? En az 3 nesne bulduğunda NAVIGATE'e geçer
#
# 2. GİT (NAVIGATE)
#    - Ne zaman? Hangi nesneyi toplayacağımızı biliyorsak
#    - Ne yapar? En yakın, toplanmamış nesneye doğru hareket eder
#    - Nereye geçer? Nesneye 0.90 metre (GRASP_DIST + 0.5) yaklaştığında APPROACH'e geçer
#
# 3. YAKLAŞ (APPROACH)
#    - Ne zaman? Hedef nesneye yaklaştıysak
#    - Ne yapar? Kolunu uzatmaya başlar (REACH komutu gönderir)
#    - Nereye geçer? Nesneye 0.40 metre (GRASP_DIST) yaklaştığında veya 150 adım geçtiyse
#      DEPOSIT'e geçer (nesneyi tutup kutuya götür)
#
# 4. BIRAK (DEPOSIT)
#    - Ne zaman? Nesneyi tutup kutuya götürüyorsak
#    - Ne yapar? Hedef kutuya doğru hareket eder, kolu HOLD modunda tutar
#    - Nereye geçer? Kutuya 0.90 metre (DEPOSIT_DIST) yaklaştığında veya 400 adım geçtiyse
#      RELEASE komutu gönderip NAVIGATE'e geçer (sıradaki nesneye)

class CollectionStateMachine:
    """
    Toplama Durum Makinesi - Robotun ne yapacağına karar veren yüksek seviyeli beyin
    
    Bu sınıfın 'step()' metodu her planlama adımında (10 Hz) çağrılır.
    Robotun konumuna ve nesne haritasına bakarak karar verir.
    """
    
    # 🗺️ ÖNCEDEN PLANLANMIŞ SERPANTİN YOL NOKTALARI
    # Bu noktalar, robotun KEŞFET (EXPLORE) modunda dolaşacağı yolu belirler.
    # Serpantin (yılan gibi) desen, alanı verimli şekilde taramak için kullanılır.
    # X koordinatları: -13.5 ile -6.5 arası (alanın merkezi)
    # Y koordinatları: -13.5 ile -5.5 arası (yukarı aşağı zigzag)
    # 
    # Yol haritası (yaklaşık):
    # 1. (-13.5, -13.5) → sol alt köşe
    # 2. (-6.5, -13.5)  → sağ alt köşe (saga git)
    # 3. (-6.5, -10.5)  → biraz yukarı çık
    # 4. (-13.5, -10.5) → sola git (geri)
    # 5. (-13.5, -7.5)  → biraz daha yukarı
    # 6. (-6.5, -7.5)   → saga git
    # 7. (-6.5, -5.5)   → en yukarı
    # 8. (-13.5, -5.5)  → sola git (tamamlandı)
    SWEEP_WPS = [
        np.array([-13.5, -13.5]),  # 1. nokta
        np.array([-6.5, -13.5]),   # 2. nokta
        np.array([-6.5, -10.5]),   # 3. nokta
        np.array([-13.5, -10.5]),  # 4. nokta
        np.array([-13.5, -7.5]),   # 5. nokta
        np.array([-6.5, -7.5]),    # 6. nokta
        np.array([-6.5, -5.5]),    # 7. nokta
        np.array([-13.5, -5.5]),   # 8. nokta
    ]

    def __init__(self):
        """
        Durum makinesini başlangıç durumuna ayarla.
        Her şey sıfırlanır, robot KEŞFET modunda başlar.
        """
        self.state = 'EXPLORE'      # 📍 Başlangıç durumu: Keşfet
        self.wp_idx = 0             # 🗺️ Serpantin yolun hangi noktasındayız (0 = ilk nokta)
        self.target_obj_id = None   # 🎯 Hangi nesneyi hedefliyoruz (None = yok)
        self.target_xy = None       # 📍 Hedef konum (None = yok)
        self.approach_steps = 0     # ⏱️ YAKLAŞ modunda kaç adım geçti (zaman aşımı için)
        self.deposit_steps = 0      # ⏱️ BIRAK modunda kaç adım geçti (zaman aşımı için)

    def step(self, robot_xy: np.ndarray, obj_map: ObjectMap):
        """
        🧠 ANA METOD: Her planlama adımında çağrılır.
        
        📥 GİRDİLER:
        robot_xy : Robotun şu anki (X,Y) konumu
        obj_map  : Nesne haritası (ObjectMap örneği)
        
        📤 ÇIKTI:
        (nav_target_xy, arm_command_dict)
        - nav_target_xy: Robotun gitmesi gereken hedef konum (X,Y)
        - arm_command_dict: Kol kontrolcüsüne gönderilecek komut sözlüğü
        
        🔀 NASIL ÇALIŞIR?
        Şu anki duruma (self.state) bakar ve o duruma ait metodu çağırır.
        """
        # 🔀 DURUMA GÖRE YÖNLENDİR
        if self.state == 'EXPLORE':
            return self._explore(robot_xy, obj_map)
        elif self.state == 'NAVIGATE':
            return self._navigate(robot_xy, obj_map)
        elif self.state == 'APPROACH':
            return self._approach(robot_xy, obj_map)
        elif self.state == 'DEPOSIT':
            return self._deposit(robot_xy, obj_map)
        
        # 🛡️ FALLBACK (hiçbir duruma girmezse, başlangıç noktasına git ve bekle)
        return ROBOT_INIT_XY.copy(), {'mode': 'IDLE'}

    # -------------------------------------------------------------------------
    # DURUM 1: KEŞFET (EXPLORE)
    # -------------------------------------------------------------------------
    def _explore(self, robot_xy, obj_map):
        """
        🔍 KEŞFET DURUMU: Robot serpantin yolda dolaşarak nesne arar.
        
        Nasıl çalışır?
        1. Önceden planlanmış bir dizi noktayı (waypoint) sırayla takip eder
        2. Her noktaya 1.2 metre yaklaştığında bir sonraki noktaya geçer
        3. Tüm noktalar bittiğinde başa döner (döngü)
        4. Eğer haritada 3 veya daha fazla nesne varsa, NAVIGATE durumuna geçer
        
        📤 ÇIKTI:
        (hedef_konum, kol_komutu) → kol komutu her zaman IDLE (bekle)
        """
        # 🗺️ HENÜZ GİDİLECEK NOKTALAR VAR MI?
        if self.wp_idx < len(self.SWEEP_WPS):
            # Mevcut hedef noktayı al
            wp = self.SWEEP_WPS[self.wp_idx]
            
            # 📏 BU NOKTADA MIYIZ? (1.2 metre yakınlık yeterli)
            if np.linalg.norm(wp - robot_xy) < 1.2:
                # Evet, bu noktaya ulaştık → bir sonraki noktaya geç
                self.wp_idx += 1
        else:
            # 🌀 TÜM NOKTALAR BİTTİ, BAŞA DÖN (döngü)
            # (belki de hala yeterli nesne bulunamamıştır)
            self.wp_idx = 0
        
        # 🎯 YETERLİ NESNE BULDUK MU? (3 veya daha fazla)
        if len(obj_map) >= 3:
            # Evet, artık keşfetmeye gerek yok, gitme moduna geç
            self._goto('NAVIGATE')
            # Hemen NAVIGATE durumunu çalıştır (böylece gecikme olmaz)
            return self._navigate(robot_xy, obj_map)
        
        # 🗺️ KEŞFETMEYE DEVAM: Sıradaki hedef noktayı al
        # min() ile liste sınırlarını aşmayı engelliyoruz
        target = self.SWEEP_WPS[min(self.wp_idx, len(self.SWEEP_WPS) - 1)]
        
        # Kol beklemede (IDLE), hedef noktaya git
        return target, {'mode': 'IDLE'}

    # -------------------------------------------------------------------------
    # DURUM 2: GİT (NAVIGATE)
    # -------------------------------------------------------------------------
    def _navigate(self, robot_xy, obj_map):
        """
        🎯 GİT DURUMU: En yakın, toplanmamış nesneye doğru hareket et.
        
        Nasıl çalışır?
        1. Haritadan robota en yakın toplanmamış nesneyi bul
        2. Eğer hiç nesne yoksa, KEŞFET durumuna geri dön
        3. Hedef nesneyi kaydet (target_obj_id, target_xy)
        4. Eğer nesneye 0.9 metre (GRASP_DIST + 0.5) yaklaştıysak, YAKLAŞ durumuna geç
        5. Değilse, doğrudan nesneye git
        
        📤 ÇIKTI:
        (hedef_konum, kol_komutu) → kol komutu IDLE (henüz kol hareketi yok)
        """
        # 🎯 EN YAKIN NESNEYİ BUL
        oid, pos = obj_map.nearest_uncollected(robot_xy)
        
        # ⚠️ HİÇ NESNE YOK MU?
        if oid is None:
            # Nesne kalmadı, tekrar keşfetmeye başla
            self._goto('EXPLORE')
            return self._explore(robot_xy, obj_map)
        
        # 📝 HEDEF NESNEYİ KAYDET
        self.target_obj_id = oid
        self.target_xy = pos[:2].copy()  # Sadece X,Y (Z'ye şimdilik ihtiyaç yok)
        
        # 📏 MESAFEYİ HESAPLA
        dist = np.linalg.norm(self.target_xy - robot_xy)
        
        # 🚪 YAKLAŞMA EŞİĞİNE GELDİK Mİ? (0.9 metre)
        if dist < GRASP_DIST + 0.5:
            # Evet, yaklaştık → YAKLAŞ durumuna geç
            self._goto('APPROACH')
            return self._approach(robot_xy, obj_map)
        
        # 🏃 HEDEFE GİT (kol hala IDLE)
        return self.target_xy, {'mode': 'IDLE'}

    # -------------------------------------------------------------------------
    # DURUM 3: YAKLAŞ (APPROACH)
    # -------------------------------------------------------------------------
    def _approach(self, robot_xy, obj_map):
        """
        🤚 YAKLAŞ DURUMU: Nesneye son yaklaşma, kolu uzatmaya başla.
        
        Nasıl çalışır?
        1. Her adımda yaklaşma sayacını (approach_steps) 1 artır
        2. Kol komutunu REACH (uzan) olarak gönder
        3. Eğer nesneye 0.4 metre (GRASP_DIST) yaklaştıysak VEYA 150 adım geçtiyse:
           a. Kol komutunu GRASP (tut) olarak değiştir
           b. Nesneyi haritada "toplanmış" (done) olarak işaretle
           c. BIRAK durumuna geç, hedefi kutu olarak ayarla
        4. Değilse, nesneye doğru ilerlemeye devam et
        
        📤 ÇIKTI:
        (hedef_konum, kol_komutu) → kol REACH veya GRASP olabilir
        """
        # ⏱️ SAYACI ARTIR (zaman aşımı için)
        self.approach_steps += 1
        
        # 📍 HEDEF NESNENİN 3D KONUMUNU AL
        pos3d = obj_map.pos_of(self.target_obj_id) if self.target_obj_id is not None else None
        
        # 📏 NESNEYE OLAN MESAFE (2D)
        dist = (np.linalg.norm(self.target_xy - robot_xy)
                if self.target_xy is not None else 999.0)
        
        # 🤚 KOL KOMUTU: UZAN (REACH)
        arm_cmd = {'mode': 'REACH', 'target_pos_w': pos3d, 'obj_id': self.target_obj_id}
        
        # 🎯 TUTMA KOŞULU: Ya çok yaklaştık (40cm) YA DA çok bekledik (150 adım)
        if dist < GRASP_DIST or self.approach_steps > 150:
            # ✨ ŞİMDİ TUT! (GRASP)
            arm_cmd = {'mode': 'GRASP', 'target_pos_w': pos3d, 'obj_id': self.target_obj_id}
            
            # ✅ NESNEYİ TOPLANMIŞ OLARAK İŞARETLE
            if self.target_obj_id is not None:
                obj_map.mark_done(self.target_obj_id)
            
            # 🔄 SAYAÇLARI SIYIRLA
            self.approach_steps = 0
            self.target_obj_id = None
            
            # 🚚 BIRAK DURUMUNA GEÇ (nesneyi kutuya götür)
            self._goto('DEPOSIT')
            
            # Hedef olarak KUTUYU göster, kol komutu GRASP
            return TARGET_BIN_XY.copy(), arm_cmd
        
        # 🏃 HENÜZ TUTMA ZAMANI DEĞİL, YAKLAŞMAYA DEVAM
        return self.target_xy, arm_cmd

    # -------------------------------------------------------------------------
    # DURUM 4: BIRAK (DEPOSIT)
    # -------------------------------------------------------------------------
    def _deposit(self, robot_xy, obj_map):
        """
        📦 BIRAK DURUMU: Nesneyi tutarak hedef kutuya git ve bırak.
        
        Nasıl çalışır?
        1. Her adımda bırakma sayacını (deposit_steps) 1 artır
        2. Kutuya doğru hareket et, kol komutu HOLD (tutuşu koru)
        3. Eğer kutuya 0.9 metre (DEPOSIT_DIST) yaklaştıysak VEYA 400 adım geçtiyse:
           a. Kol komutunu RELEASE (bırak) olarak değiştir
           b. GİT (NAVIGATE) durumuna geç (sıradaki nesneye)
        4. Değilse, kutuya doğru ilerlemeye devam et
        
        📤 ÇIKTI:
        (hedef_konum, kol_komutu) → kol HOLD veya RELEASE olabilir
        """
        # ⏱️ SAYACI ARTIR (zaman aşımı için)
        self.deposit_steps += 1
        
        # 📏 KUTUYA OLAN MESAFE
        dist_bin = np.linalg.norm(TARGET_BIN_XY - robot_xy)
        
        # 🎯 BIRAKMA KOŞULU: Ya kutuya yaklaştık (90cm) YA DA çok bekledik (400 adım)
        if dist_bin < DEPOSIT_DIST or self.deposit_steps > 400:
            # ✨ NESNEYİ BIRAK! (RELEASE)
            arm_cmd = {'mode': 'RELEASE'}
            
            # 🔄 SAYACI SIYIRLA
            self.deposit_steps = 0
            
            # 🎯 GİT DURUMUNA DÖN (sıradaki nesneye)
            self._goto('NAVIGATE')
            
            return self._navigate(robot_xy, obj_map)
        
        # 🏃 HENÜZ BIRAKMA ZAMANI DEĞİL, KUTUYA DOĞRU İLERLE
        # Kol komutu HOLD (tutuşu koru, nesneyi düşürme)
        return TARGET_BIN_XY.copy(), {'mode': 'HOLD'}

    # -------------------------------------------------------------------------
    # YARDIMCI METOD: DURUM DEĞİŞTİRME
    # -------------------------------------------------------------------------
    def _goto(self, new_state: str):
        """
        🔄 Durum değiştirme metodu.
        
        📥 GİRDİ:
        new_state : Yeni durum adı ('EXPLORE', 'NAVIGATE', 'APPROACH', 'DEPOSIT')
        
        Ne yapar?
        1. Konsola durum değişikliğini yazdırır (debug/izleme için)
        2. self.state değişkenini yeni duruma ayarlar
        """
        print(f"[FSM] {self.state} -> {new_state}")  # 🖨️ Konsola yazdır
        self.state = new_state  # 📝 Durumu güncelle


# =================================================================================
# ÇÖZÜM SINIFI (AlgSolution) - TESLİM EDİLECEK ANA SINIF
# =================================================================================
# Bu sınıf, yarışma/çalışma ortamının beklediği arayüzü (interface) sağlar.
# Ortam (simülasyon), her kontrol adımında 'predicts()' metodunu çağırır.
# Bu metod, robotun tüm eklemlerine (20 DoF) göndereceği aksiyonları döndürmelidir.
#
# 📌 ÖNEMLİ: Bu sınıfın ADI DEĞİŞTİRİLEMEZ! Ortam 'AlgSolution' adını bekler.

class AlgSolution:
    """
    Ana Planlama Sınıfı - Robotun beyni
    
    Bu sınıf dört ana modülü birleştirir:
    - ObjectMap (Nesne Haritası)
    - ObjectLocalizer (Nesne Konumlandırıcı)
    - NavigationController (Navigasyon Kontrolcüsü)
    - CollectionStateMachine (Durum Makinesi)
    
    Ayrıca önceden eğitilmiş bir yürüme politikası (loco_policy) kullanır.
    Bu politika, bir yapay sinir ağıdır ve girdi olarak robotun durumunu alıp
    çıktı olarak bacak eklem hareketlerini üretir.
    """
    
    # 🦵 BACAK BOYUTU: 12 eklem
    LEG_DIM = 12
    
    # 🦾 KOL BOYUTU: 8 eklem
    ARM_DIM = 8
    
    # 📍 EKLEM İNDEKSLERİ (hangi indeks hangi ekleme ait)
    # Bacaklar: indeks 0-11
    LEG_IDX = list(range(12))  # [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    
    # Kollar: indeks 12-19
    ARM_IDX = list(range(12, 20))  # [12, 13, 14, 15, 16, 17, 18, 19]
    
    # 🔄 EĞİTİM ↔ ORTAM AKSİYON ÖLÇEKLENDİRMESİ
    # Yapay zeka politikası, eğitim sırasında belirli bir aralıkta aksiyon üretecek şekilde eğitilmiştir.
    # Ancak simülasyon ortamı farklı bir aralık bekler. Bu dönüşümler aradaki farkı kapatır.
    # 
    # TRAIN2ENV: Eğitim aksiyonunu → Ortam aksiyonuna çevirir
    # ENV2TRAIN: Ortam aksiyonunu → Eğitim aksiyonuna çevirir (tersi)
    # 
    # Neden her bacak için 3 değer? Her bacakta 3 eklem var: Kalça, Diz, Bilek.
    # 4 bacak × 3 eklem = 12 değer.
    TRAIN2ENV = torch.tensor([0.25, 0.5, 0.5] * 4, dtype=torch.float32)
    ENV2TRAIN = torch.tensor([4.0, 2.0, 2.0] * 4, dtype=torch.float32)

    def __init__(self):
        """
        🏗️ Planlayıcıyı başlat.
        
        Ne yapar?
        1. Yapay zeka politikasını (policy.pt) dosyasından yükler
        2. Dört planlama modülünü oluşturur (ObjectMap, ObjectLocalizer, vb.)
        3. Robotun başlangıç durumunu ayarlar (konum, yön)
        4. Adım sayacını ve planlama değişkenlerini sıfırlar
        """
        
        # 💻 HANGİ CİHAZI KULLANACAĞIMIZI BELİRLE
        # 'cuda' = NVIDIA ekran kartı (GPU), 'cpu' = işlemci
        # GPU'da derin öğrenme işlemleri çok daha hızlıdır.
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 🧠 ÖNCEDEN EĞİTİLMİŞ YÜRÜME POLİTİKASINI YÜKLE
        # Bu dosya (policy.pt), daha önce milyonlarca simülasyon adımında eğitilmiş bir yapay sinir ağı içerir.
        # TorchScript formatında kaydedilmiştir (.pt uzantısı)
        #
        # 📁 DOSYA YOLU: Bu kod dosyasının bulunduğu klasördeki 'policy.pt'
        # os.path.dirname(os.path.abspath(__file__)) → şu anki dosyanın klasörü
        policy_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'policy.pt')
        
        # torch.jit.load() : TorchScript formatındaki modeli yükler
        self.loco_policy = torch.jit.load(policy_path, map_location=self.device)
        
        # 🧠 MODELİ DEĞERLENDİRME MODUNA AL
        # .eval() : Dropout, BatchNorm gibi katmanları eğitim değil, değerlendirme modunda çalıştır.
        self.loco_policy.eval()
        
        # 🧩 PLANLAMA MODÜLLERİNİ OLUŞTUR
        self.obj_map = ObjectMap()          # Nesne haritası
        self.localizer = ObjectLocalizer()  # Nesne konumlandırıcı
        self.nav_ctrl = NavigationController()  # Navigasyon kontrolcüsü
        self.fsm = CollectionStateMachine()     # Durum makinesi
        
        # 📍 ROBOTUN BAŞLANGIÇ DURUMU (Dead-reckoning için)
        # Dead-reckoning = Sensörlerden alınan hız bilgisini entegre ederek konum tahmini yapma
        # GPS veya mutlak konum sensörü yoksa kullanılan yöntem
        self.robot_xy = ROBOT_INIT_XY.copy().astype(np.float64)  # Başlangıç (X,Y)
        self.robot_z = 0.68   # Robot gövdesinin yerden yüksekliği (68 cm - sabit)
        self.robot_yaw = 0.0  # Başlangıç yönü: 0 radyan (dümdüz ileri)
        
        # ⏱️ ADIM SAYACI VE ÖNCEKİ PLANLAMA SONUÇLARI
        self.step_count = 0                     # Kaç kontrol adımı geçti
        self.nav_target_xy = ROBOT_INIT_XY.copy()  # En son planlanan hedef konum
        self.arm_command = {'mode': 'IDLE'}    # En son planlanan kol komutu

    # -------------------------------------------------------------------------
    # ZORUNLU ARABİRİM METODLARI (Ortam tarafından çağrılır)
    # -------------------------------------------------------------------------
    
    def get_action_spec(self) -> dict[str, dict[str, Any]] | None:
        """
        🔧 Ortama aksiyon uzayı hakkında bilgi verir (opsiyonel).
        
        Bu metod, robotun hangi aksiyonları alabileceğini belirtmek için kullanılır.
        None döndürmek = ortamın varsayılan ayarlarını kullan.
        """
        return None  # Varsayılanı kullan (bacak ve kol için scale=0.5)
    
    def predicts(self, obs: dict, current_score: float) -> dict:
        """
        🧠 ANA METOD: Her kontrol adımında ortam tarafından çağrılır.
        
        📥 GİRDİLER:
        obs           : Gözlem sözlüğü (proprioception, görüntüler, vb.)
        current_score : Şu ana kadar alınan toplam puan
        
        📤 ÇIKTI:
        {
            'action': [20 tane float] → 20 eklemin hedef pozisyonları
            'giveup': False → robot pes etmesin (True derse görev başarısız sayılır)
        }
        
        🔄 ÇALIŞMA SIRASI:
        1. Robotun konumunu güncelle (dead-reckoning)
        2. Her 5 adımda bir: kamera ile nesneleri tespit et ve haritayı güncelle
        3. Her 5 adımda bir: durum makinesini çalıştır (hedef + kol komutu)
        4. Hedefe gitmek için hız komutu hesapla
        5. Hız komutunu → bacak hareketlerine dönüştür (yapay zeka politikası)
        6. Kol hareketlerini hesapla (teammate'in yazacağı kod)
        7. Tüm eklem aksiyonlarını birleştir ve döndür
        """
        
        # 📡 1. PROPRIOCEPTION VERİSİNİ AL
        # Proprioception = Robotun kendi vücudundan aldığı duyusal bilgi
        # Örneğin: eklem açıları, hız, eğim, ivme
        proprio = obs['proprio'].to(self.device)  # GPU/CPU'ya taşı
        
        # 🔢 TOPLAM EKLEM SAYISINI HESAPLA
        # proprio vektörünün boyutu = 12 (temel bilgiler) + 3 × eklem_sayısı
        # Denklem: boyut = 12 + 3*DoF → DoF = (boyut - 12) / 3
        action_dim = (int(proprio.shape[-1]) - 12) // 3  # 20 çıkmalı (B2+Piper)
        
        # 📍 2. ROBOT KONUMUNU GÜNCELLE (Dead-reckoning) - Her adımda (50Hz)
        self._update_pose(proprio)
        
        # 🗺️ 3. ALGILAMA + PLANLAMA - Sadece kamera hızında (10Hz)
        # CAM_INTERVAL = 5, yani her 5 kontrol adımında bir
        if self.step_count % CAM_INTERVAL == 0:
            # 🎯 3a. Kamera görüntüsünden nesneleri tespit et ve haritayı güncelle
            self._update_obj_map(obs)
            
            # 🧠 3b. Durum makinesini çalıştır (hedef ve kol komutu üret)
            self.nav_target_xy, self.arm_command = self.fsm.step(
                self.robot_xy, self.obj_map
            )
        
        # 🎛️ 4. HIZ KOMUTU ÜRET - Hedefe gitmek için
        vel_cmd = self.nav_ctrl.compute(self.robot_xy, self.robot_yaw, self.nav_target_xy)
        
        # 🦵 5. HIZ KOMUTUNU → BACAK HAREKETLERİNE DÖNÜŞTÜR
        policy_obs = self._build_policy_obs(proprio, vel_cmd, action_dim)
        full_action = self._run_loco(policy_obs, action_dim)
        
        # 🦾 6. KOL HAREKETLERİNİ HESAPLA (Takım arkadaşı bu metodu dolduracak)
        arm_action = self._get_arm_action(obs, self.arm_command, proprio)
        full_action[:, self.ARM_IDX] = arm_action
        
        # 🔢 7. SAYACI ARTIR (bir sonraki adıma hazırlan)
        self.step_count += 1
        
        # 📤 SONUÇLARI DÖNDÜR
        return {
            'action': full_action.squeeze(0).cpu().tolist(),  # 20 elemanlı liste
            'giveup': False,  # Pes etme, devam et
        }

    # -------------------------------------------------------------------------
    # YARDIMCI METODLAR (Internal helpers)
    # -------------------------------------------------------------------------
    
    def _update_pose(self, proprio: torch.Tensor) -> None:
        """
        📍 ROBOT KONUMUNU GÜNCELLE (Dead-reckoning / Ölü hesaplama)
        
        Bu metod, robottan alınan hız bilgisini kullanarak robotun dünyadaki konumunu tahmin eder.
        
        Proprioception vektörünün içeriği (envs_base_cfg.py'den):
        
        İNDEKS | İÇERİK          | AÇIKLAMA
        -------------------------------------
        0:3    | base_lin_vel    | Gövde lineer hızı [vx, vy, vz] (body frame)
        3:6    | base_ang_vel    | Gövde açısal hızı [wx, wy, wz] (body frame)
        6:9    | velocity_commands| Ortamdan gelen hız komutu (genelde kullanılmaz)
        9:12   | projected_gravity| Yerçekimi vektörü (eğim tespiti için)
        12:    | joint_pos/vel/act| Eklem pozisyonları, hızları, son aksiyonlar
        
        Bu metotta sadece lineer hızın x ve y bileşenleri ile açısal hızın z bileşenini kullanıyoruz.
        """
        
        # 📊 PROPRIOCEPTION VERİSİNİ NUMPY'YE ÇEVİR
        p = proprio[0].cpu().numpy()  # [0] = batch boyutunu kaldır
        
        # 🚀 GÖVDE HIZLARINI AL
        vx_b = float(p[0])    # Body frame'de ileri hız (vx)
        vy_b = float(p[1])    # Body frame'de yan hız (vy)
        omega_z = float(p[5]) # Body frame'de dönüş hızı (açısal hızın z bileşeni)
        
        # 🔄 YÖN AÇISINI (YAW) GÜNCELLE
        # Açısal hızı zaman adımı ile çarp → açı değişimi
        # Yeni açı = eski açı + (açısal_hız × zaman_adımı)
        self.robot_yaw += omega_z * CTRL_DT
        
        # 📐 AÇIYI NORMALİZE ET (-π ile +π arasına getir)
        # % (modulo) işlemi ile açıyı 2π'ye bölüp kalanı alırız.
        # Örnek: 400° mod 360° = 40°
        self.robot_yaw = (self.robot_yaw + math.pi) % (2 * math.pi) - math.pi
        
        # 🗺️ DÜNYA KOORDİNATINDAKİ HIZI HESAPLA
        # Robotun body frame'deki hızını, dünya frame'ine çevirmemiz gerekir.
        # Dönüşüm formülü:
        #   vx_world = vx_body × cos(yaw) - vy_body × sin(yaw)
        #   vy_world = vx_body × sin(yaw) + vy_body × cos(yaw)
        #
        # Bu formül, bir vektörü döndürmek için kullanılan standart rotasyon matrisinden gelir.
        c = math.cos(self.robot_yaw)  # kosinüs
        s = math.sin(self.robot_yaw)  # sinüs
        
        # Dönüşümü uygula
        vx_world = vx_b * c - vy_b * s
        vy_world = vx_b * s + vy_b * c
        
        # 📍 KONUMU GÜNCELLE (hız × zaman)
        self.robot_xy[0] += vx_world * CTRL_DT
        self.robot_xy[1] += vy_world * CTRL_DT
        
        # NOT: robot_z (yerden yükseklik) sabit 0.68, güncellenmiyor.

    def _update_obj_map(self, obs: dict) -> None:
        """
        🎯 KAMERA GÖRÜNTÜSÜNDEN NESNELERİ TESPİT ET VE HARİTAYI GÜNCELLE
        
        📥 GİRDİ:
        obs : Gözlem sözlüğü, içinde 'image' anahtarı ve 'head_depth' derinlik görüntüsü
        
        Ne yapar?
        1. Gözlem sözlüğünden derinlik görüntüsünü al
        2. ObjectLocalizer ile görüntüdeki nesnelerin dünya koordinatlarını bul
        3. Bu koordinatları ObjectMap'e ekle/güncelle
        """
        
        # 🖼️ GÖRÜNTÜLERİ AL
        images = obs.get('image')  # 'image' anahtarı var mı?
        
        # Eğer görüntü yoksa veya beklenen formatta değilse, hiçbir şey yapma
        if not isinstance(images, dict):
            return
        
        # 📷 KAMERADAN DERİNLİK GÖRÜNTÜSÜNÜ AL
        head_depth = images.get('head_depth')  # 'head_depth' anahtarı var mı?
        if head_depth is None:
            return
        
        # 🔧 GÖRÜNTÜYÜ DOĞRU FORMATTA DÜZENLE
        if isinstance(head_depth, torch.Tensor):
            # Torch tensör ise → NumPy dizisine çevir
            d = head_depth[0].cpu().numpy().astype(np.float32)
        else:
            # Zaten NumPy ise → doğrudan kullan
            d = np.asarray(head_depth[0], dtype=np.float32)
        
        # 🖼️ GÖRÜNTÜ BOYUTUNU KONTROL ET
        # Derinlik görüntüsü genellikle [Yükseklik, Genişlik] şeklindedir.
        # Bazen [Yükseklik, Genişlik, 1] şeklinde 3 kanallı olabilir (son kanal gereksiz).
        if d.ndim == 3:  # 3 boyutlu ise (Y, W, 1)
            d = d[:, :, 0]  # Son kanalı at
        
        # Eğer hala 2 boyutlu değilse, geçersizdir
        if d.ndim != 2:
            return
        
        # 🎯 NESNELERİ TESPİT ET
        detections = self.localizer.detect(
            d,                          # Derinlik görüntüsü
            self.robot_xy,              # Robot konumu
            self.robot_z,               # Robot yüksekliği
            self.robot_yaw              # Robot yönü
        )
        
        # 🗺️ TESPİT EDİLEN NESNELERİ HARİTAYA EKLE
        if detections:
            self.obj_map.update(detections)

    def _build_policy_obs(
        self,
        proprio: torch.Tensor,
        vel_cmd: list,
        action_dim: int,
    ) -> torch.Tensor:
        """
        🧠 YÜRÜME POLİTİKASI İÇİN GÖZLEM VEKTÖRÜ OLUŞTUR
        
        Yapay zeka politikası, eğitim sırasında belirli bir gözlem formatı görmüştür.
        Bu metod, mevcut propriosepsiyon verisini o formata dönüştürür.
        
        📥 GİRDİLER:
        proprio     : Orijinal propriosepsiyon vektörü
        vel_cmd     : Planlanan hız komutu [vx, vy, omega_z]
        action_dim  : Toplam eklem sayısı (20)
        
        📤 ÇIKTI:
        Politikaya verilecek gözlem tensörü
        """
        
        p = proprio  # shape [1, D] (batch=1, D=12+3*20=72)
        
        # 📊 BİLEŞENLERE AYIR
        base_ang_vel = p[:, 3:6]           # Açısal hız (wx, wy, wz)
        projected_gravity = p[:, 9:12]     # Yerçekimi vektörü (eğim)
        
        # Tüm eklemlere ait bilgiler
        joint_pos_all = p[:, 12 : 12 + action_dim]      # Eklem pozisyonları (20 tane)
        joint_vel_all = p[:, 12 + action_dim : 12 + 2*action_dim]  # Eklem hızları (20 tane)
        actions_all = p[:, 12 + 2*action_dim : 12 + 3*action_dim]   # Son aksiyonlar (20 tane)
        
        # 🦵 SADECE BACAK EKLEMLERİNİ AL (0-11)
        joint_pos_leg = joint_pos_all[:, self.LEG_IDX]   # 12 tane
        joint_vel_leg = joint_vel_all[:, self.LEG_IDX]   # 12 tane
        actions_leg = actions_all[:, self.LEG_IDX]       # 12 tane
        
        # 🎛️ PLANLANAN HIZ KOMUTUNU TENSÖRE ÇEVİR
        # .unsqueeze(0) : [3] → [1, 3] (batch boyutu ekle)
        vel_t = torch.tensor(vel_cmd, dtype=torch.float32, device=self.device).unsqueeze(0)
        
        # 🔄 AKSİYONLARI EĞİTİM ÖLÇEĞİNE DÖNÜŞTÜR
        # Ortam aksiyonları, eğitim aksiyonlarından farklı ölçektedir.
        scale = self.ENV2TRAIN.to(self.device)
        actions_train_leg = actions_leg * scale
        
        # 🧩 TÜM BİLEŞENLERİ BİRLEŞTİR
        # Politikaya verilecek gözlem vektörü:
        # [açısal_hız (3) × 0.25, yerçekimi (3), hız_komutu (3), eklem_poz(12), eklem_hız(12)×0.05, son_aksiyon(12)]
        # Toplam: 3 + 3 + 3 + 12 + 12 + 12 = 45
        return torch.cat([
            base_ang_vel * 0.25,        # Açısal hız (ölçeklenmiş)
            projected_gravity,           # Yerçekimi vektörü
            vel_t,                       # Hız komutu
            joint_pos_leg,               # Eklem pozisyonları
            joint_vel_leg * 0.05,        # Eklem hızları (ölçeklenmiş)
            actions_train_leg,           # Önceki aksiyonlar (eğitim ölçeğinde)
        ], dim=-1)

    def _run_loco(self, policy_obs: torch.Tensor, action_dim: int) -> torch.Tensor:
        """
        🦿 YÜRÜME POLİTİKASINI ÇALIŞTIR VE BACAK AKSİYONLARINI ÜRET
        
        📥 GİRDİ:
        policy_obs : Politikaya verilecek gözlem tensörü
        action_dim : Toplam eklem sayısı (20)
        
        📤 ÇIKTI:
        full_action : 20 eklemin tamamı için aksiyon tensörü (bacaklar dolu, kollar sıfır)
        """
        
        # 🧠 POLİTİKAYI ÇALIŞTIR (gradyan hesaplama kapalı - inference mode)
        with torch.inference_mode():  # .no_grad() ile benzer, daha hızlı
            leg_train = self.loco_policy(policy_obs)
        
        # 🔄 ÇIKTI TİP KONTROLÜ VE DÜZELTME
        if not isinstance(leg_train, torch.Tensor):
            leg_train = torch.as_tensor(leg_train, device=self.device)
        leg_train = leg_train.float().to(self.device)
        
        # 📐 BOYUT KONTROLÜ (batch boyutu ekle)
        if leg_train.ndim == 1:
            leg_train = leg_train.unsqueeze(0)  # [12] → [1, 12]
        
        # 🔄 EĞİTİM AKSİYONLARINI → ORTAM AKSİYONLARINA DÖNÜŞTÜR
        scale = self.TRAIN2ENV.to(self.device)
        leg_env = leg_train * scale
        
        # 🧩 TÜM EKLEMLER İÇİN AKSİYON TENSÖRÜ OLUŞTUR (başlangıçta hepsi sıfır)
        action = torch.zeros(1, action_dim, device=self.device)
        
        # 🦵 BACAK EKLEMLERİNE DEĞERLERİ YERLEŞTİR
        action[:, self.LEG_IDX] = leg_env
        
        # 🦾 KOL EKLEMLERİ ŞU ANDA SIFIR (teammate daha sonra dolduracak)
        return action

    # =================================================================================
    # 👥 TAKIM ARKADAŞI: KOL KONTROLÜNÜZÜ AŞAĞIDAKİ METODA YAZIN
    # =================================================================================
    def _get_arm_action(
        self,
        obs: dict,
        arm_command: dict,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        """
        🤚 KOL AKSİYONLARINI HESAPLA (TAKIM ARKADAŞI TARAFINDAN DOLDURULACAK)
        
        Bu metod, durum makinesinden gelen arm_command'e göre kol eklemlerinin
        hedef pozisyonlarını veya torklarını hesaplar.
        
        📥 GİRDİLER:
        obs          : Tüm gözlemler (görüntü, derinlik, vb.) - ihtiyaç halinde
        arm_command  : Durum makinesinden gelen kol komutu sözlüğü
                      {'mode': 'REACH', 'target_pos_w': np.array([x,y,z]), 'obj_id': int}
        proprio      : Propriosepsiyon verisi (eklem pozisyonları, hızlar, vb.)
        
        📤 ÇIKTI:
        torch.Tensor shape [1, 8] : 8 kol eklemi için aksiyonlar
        (Bu aksiyonlar, simülasyonun beklediği formatta olmalıdır)
        
        ========================================================================
        📚 KOL KOMUTLARI AÇIKLAMALARI:
        ========================================================================
        
        'IDLE':
            - Kol boşta, hiçbir şey yapma.
            - Genellikle "home" pozisyonunda bekle.
            - Örnek: Tüm eklemleri sıfır konumuna getir (veya olduğu yerde tut)
        
        'REACH':
            - Kolu, target_pos_w (dünya koordinatında) noktasının ÜZERİNE getir.
            - Nesneyi henüz tutma, sadece elini üzerine konumlandır.
            - target_pos_w: [x, y, z] metre cinsinden, örneğin [-8.2, -9.5, 0.15]
        
        'GRASP':
            - Kolu target_pos_w noktasına getir VE parmakları kapat (nesneyi tut).
            - Bu komuttan sonra robot nesneyi tutuyor olacak.
            - obj_id: Hangi nesnenin tutulduğu (haritada işaretlemek için)
        
        'HOLD':
            - Nesneyi tutmaya devam et, kolu sabit tut.
            - Robot kutuya yürürken bu modda olacak.
            - Nesneyi düşürmemek için sıkı tut.
        
        'RELEASE':
            - Parmakları aç, nesneyi bırak.
            - Kutuya vardığında bu komut gönderilir.
            - Sonrasında kol 'IDLE' moduna dönebilir veya yeni nesneye hazırlanabilir.
        
        ========================================================================
        📐 TERS KİNEMATİK (Inverse Kinematics / IK) NEDİR?
        ========================================================================
        
        İleri Kinematik (Forward Kinematics):
            - Verilen eklem açılarıyla, elin (end effector) uzaydaki konumunu hesaplar.
            - Örnek: Eklem açıları [10°, 20°, 30°] → el (x=0.5, y=0.2, z=0.3)
        
        Ters Kinematik (Inverse Kinematics):
            - Tam tersi: Hedef el konumu verildiğinde, hangi eklem açılarına ihtiyaç olduğunu bulur.
            - Örnek: Hedef el (x=0.5, y=0.2, z=0.3) → eklem açıları [10°, 20°, 30°]
        
        Ters kinematik genellikle:
        1. Analitik çözüm: Robot kolunun geometrisi biliniyorsa formülle çözülebilir.
        2. Sayısal çözüm (Jacobian tabanlı): Her adımda küçük adımlarla yakınsama.
        3. Öğrenilmiş çözüm: Yapay zeka ile eğitilmiş bir politika.
        
        ========================================================================
        🛠️ ÖNERİLEN UYGULAMA YAKLAŞIMI:
        ========================================================================
        
        1. Robot kolunun DENAVİT-HARTENBERG (DH) parametrelerini edin.
           (Her eklemin uzunluğu, dönme ekseni, ofsetleri)
        
        2. İleri kinematik fonksiyonunu yaz: eklem_açıları → el_konumu
        
        3. Ters kinematik fonksiyonunu yaz:
           - Hedef konuma ulaşana kadar eklem açılarını iteratif olarak güncelle
           - Jacobian matrisi kullan (hız seviyesinde IK)
        
        4. Parmak (gripper) kontrolü:
           - GRASP: Parmakları kapalı konuma getir
           - RELEASE: Parmakları açık konuma getir
           - HOLD/IDLE: Parmakları mevcut konumda tut
        
        5. Çarpışma önleme (collision avoidance):
           - Kol, robotun kendi gövdesine veya bacaklarına çarpmasın
           - Eklem sınırları içinde kal (joint limits)
        
        ========================================================================
        💡 BASİT BİR BAŞLANGIÇ (STUB):
        ========================================================================
        """
        
        # ---------------- ÖRNEK BASİT KONTROL (GERÇEK KODLA DEĞİŞTİRİN) ----------------
        # Bu örnekte kol sabit pozisyonda duruyor (home pozisyonu).
        # Gerçek uygulamada buraya IK ve tutma kontrolü yazılmalıdır.
        
        # 🤚 Kol aksiyonlarını sıfırla (tüm eklemler mevcut konumlarını korusun)
        # Gerçek uygulamada buraya hedef eklem açılarını hesaplayan kodu yazın!
        
        arm_action = torch.zeros(1, self.ARM_DIM, device=self.device)
        
        # Örnek: arm_command moduna göre farklı davranış
        # Bu kısmı kendi IK çözücünüzle değiştirmelisiniz!
        """
        mode = arm_command.get('mode', 'IDLE')
        
        if mode == 'IDLE':
            # Kolu home pozisyonuna getir
            home_joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            arm_action = torch.tensor([home_joints], device=self.device)
            
        elif mode == 'REACH':
            # target_pos_w dünya koordinatından, kolun tabanına göre konumu hesapla
            target = arm_command.get('target_pos_w')
            if target is not None:
                # target → robot taban koordinatına çevir (dünya → gövde)
                # IK ile hedef eklem açılarını hesapla
                # arm_action = ik_solver(target)
                pass
                
        elif mode == 'GRASP':
            # REACH ile aynı, ama parmakları kapat
            # Ek olarak gripper joint'leri kapalı konuma getir
            pass
            
        elif mode == 'HOLD':
            # Mevcut eklem pozisyonlarını koru
            # proprio'dan mevcut kol pozisyonlarını al
            current_arm_joints = proprio[0, 12:20]
            arm_action = current_arm_joints.unsqueeze(0)
            
        elif mode == 'RELEASE':
            # Parmakları aç
            pass
        """
        
        return arm_action