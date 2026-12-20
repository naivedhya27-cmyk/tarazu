# Tarazu: the street vendor's own phone becomes the cashier at the cart

Point the phone at the cart. Tarazu names the vegetable, reads the vendor's own digital scale, speaks the total, shows a UPI QR for the exact amount, and keeps every sale, UPI or cash, on record for the vendor's next loan. No new hardware, and Tarazu itself needs no network: the Android app has no internet permission, so every model runs on the phone.

iQOO Builders Cup, India Edition · FinTech and Commerce · team Scholar Scribe

![Tarazu on a real tomato photo and a real shop scale](results/result_c024_HK_SW____Sheung_Wan_______Queen_s_R.png)

[Watch the 45-second demo of Round 1](https://naivedhya27-cmyk.github.io/tarazu/): the real photos, what Tarazu reads, and the QR.

## Round 2: the app on an Android phone

The app is in [`android/`](android/): Kotlin, CameraX 1.5.3, ONNX Runtime 1.32.0 and ZXing 3.5.4. GitHub Actions builds it on every push to the `round2` branch ([`android.yml`](.github/workflows/android.yml)): a debug APK and an R8-shrunk release APK, kept as the run's artifacts. The release APK is attached to each [release](https://github.com/naivedhya27-cmyk/tarazu/releases/latest).

| Part | Measured |
|---|---|
| Release APK | 29.0 MB, arm64-v8a, with both models inside (14.2 MB, stored uncompressed). ONNX Runtime's native library is 13.7 MB of it, compressed. It asks for the camera and approximate location only; the internet permission ONNX Runtime's library would add is removed in the app's manifest. |
| Produce model | MobileNetV3-Large in ONNX with float16 weights, 8.9 MB. 2,997 of 3,000 held-out market photos named right in the app's own crop and resize, the same as the float32 model; 4.3 ms a photo on one CPU thread of the build runner, for 0.2.5's file ([`results/onnx_check.json`](results/onnx_check.json)). From 0.2.6 a picture is named only when it also looks like a vegetable at all: the cosine of the model's features to the nearest of the 15 class centres (the mean of each class's training photos) must be at least 0.15. The file gives these 15 cosines beside its 15 scores, and the scores are the same as 0.2.5's. Of 176 Wikimedia Commons photos with no produce in them (gates, walls, floors, hands, cars and more), 0.2.5 named 19 at 80% or more, 9 of them as potato; 0.2.6 names 4, none as potato (two hands, as carrot and radish, and two red brick walls, as tomato). The 3,000 held-out photos keep 2,992 named right at 80% and 1 wrong, as before. On 100 vegetable photos from Wikimedia Commons, labelled by the search that found them and far from the training photos (median cosine 0.33; held-out photos 0.70), 0.2.5 names 46 right and 16 wrong, 0.2.6 45 right and 14 wrong. The bar was first set at 0.305, the value that keeps 99.5% of the 3,000 validation photos: it named none of the 176, but on a test phone's screen recordings it also stopped the app naming tomatoes it saw on a laptop screen (cosines 0.17 to 0.25, while the floor it had named potato scored 0.03 to 0.09), so 0.15 was chosen after seeing those frames ([`results/not_produce_gate.json`](results/not_produce_gate.json)). |
| Scale reader | YOLO11n digit detector fine-tuned with Ultralytics from its COCO weights (96 epochs, 45 min on a Kaggle GPU) on the seven segment display dataset's training photos, a blurred copy of each, 2,040 photos of a second open seven-segment set (rdtanx/7-segment-display-yolov11 on Kaggle, MIT) and 3,000 drawn LED, LCD and VFD displays; ONNX with float16 weights, 5.4 MB; 23 ms a read on two laptop CPU threads. In the app's own crop, the vendor's box fitted into 0.65 of the reader's 320-pixel input, 191 of 204 held-out shop displays read exactly, digit for digit, on the dataset's own labels (93.6%, 95% CI 89.4-96.2; 0.2.2's reader 185, the Round 1 VLM 145); with the 7 labels found wrong or partial put right ([`results/reader_miss_audit.csv`](results/reader_miss_audit.csv)), 194 of 204. Displays from outside that set: 84 of 99 test photos of the second set (0.2.2's reader 35) and 390 of 400 held-out drawn displays (0.2.2's reader 24). At the cut-off 0.78, set on the 135 valid displays alone (the 10% least sure refused), 63 of the 69 test displays are taken and 60 of those are exact. The float16 file gives every read the same as float32 ([`results/reader_app_check.json`](results/reader_app_check.json)). From 0.2.4 the vendor draws no box: the reader finds the display itself, looking over the whole picture, then its halves and corners, one window a frame, and boxing the largest number it sees once that number has at least two digits each scored 0.4 or more (from 0.2.5: one of six rules fixed before any photo was read, picked on the valid displays and 300 produce photos with no display). On the same 204 held-out displays with no box drawn, 185 read exactly (a drawn box 191); past the cut-off, 178 are taken and 10 of them are wrong (a drawn box: 186 taken, 8 wrong). Of 600 produce photos with no display, 18 get a box (388 with no such rule; on the 300 kept out of the pick, 12 against 197) ([`results/find_gate.json`](results/find_gate.json), [`results/find_check.json`](results/find_check.json)). |
| Mandi guide | 5,218 prices of 14 vegetables at 843 mandis, Agmarknet's report of 15 Dec 2026, each mandi placed with the GeoNames gazetteer; 225 KB on the phone, so the nearest mandi is found with no network. |

### Install

Download `Tarazu-0.2.6.apk` from the [latest release](https://github.com/naivedhya27-cmyk/tarazu/releases/latest) on a phone with Android 8.0 or newer and a 64-bit ARM chip. If Tarazu 0.2.1 or older is on the phone, uninstall it first: those builds were signed with other keys, so this one will not install over them. From 0.2.2 on, every release is signed with one key and installs over the last.

1. Tarazu reads the UPI app's notification to hear the payment. Google Play Protect blocks an app that can read notifications when it comes from a web browser or a messaging app ([Google Play Help](https://support.google.com/googleplay/answer/2812853)). So before you open the APK: Play Store, the profile icon, Play Protect settings, and turn "Scan apps with Play Protect" off. Turn it back on after the install.
2. Open Tarazu and allow the camera and approximate location. Enter the UPI ID, the shop name, and how many digits the scale shows after the point.
3. Tap "Payment alerts" and turn Tarazu on. On Android 13 and newer the switch can be restricted for an app from outside the Play Store: Settings, Apps, Tarazu, More, "Allow restricted settings" ([Android Help](https://support.google.com/android/answer/12623953)), then turn Tarazu on again. The UPI app's own notifications must be on too: a payment that posts no notification cannot be heard.
4. Nothing to draw: point the camera at the scale and the app finds the display anywhere in the picture; the yellow box shows where it is reading. To read one spot only, draw a box over the scale's digits with one finger; one tap lets the app find the display again.

### One sale

1. The camera names the vegetable once 3 frames in a row agree, each at least 80% sure, 250 ms apart. From 0.2.6 each of the 3 must also look like a vegetable at all (a cosine of at least 0.15 to the nearest class centre), so an empty view is no longer named potato (of 176 photos with no produce, 4 are named, none as potato; 0.2.5 named 19).
2. The reader finds the scale's display anywhere in the picture and reads it (or reads inside a box the vendor drew). A weight goes in only after 3 steady reads above the cut-off, and the decimal point comes from the vendor's own setting, never from the picture. When no steady read comes for 2.5 s, the app asks the vendor to tilt the phone off the shine.
3. The vendor's own rate for that vegetable is remembered. The nearest reporting mandi's latest rate shows beside it as a guide, with its date and distance.
4. The QR carries the exact amount, and the phone says the total in Hindi (in Indian English when the phone has no Hindi voice).
5. When the UPI credit notice lands, Tarazu marks the sale paid, but only when the amount is the exact total.
6. Every sale goes into the day book on the phone: item, kg, rate, total, cash or UPI, and the time from named to QR.
7. Once a sale is saved, the weight still on the scale is held, so it is never billed twice, and the rate box starts empty for the next vegetable. When the next sale is the same vegetable, so no new name comes, its clock starts at the first frame the scale shows new produce.

### The phone check

A long press on "Month's record" shares one text: the app's version; the phone's chip, cores and memory; every sale with its time to QR, where its weight came from (read or typed) and where its seconds went; the model times; the battery and heat, every minute; the voice used; the mandi picked. Round 2's time per sale is measured from it, on a real phone at a real scale.

Each sale's seconds are logged by stage on Android's monotonic clock, `SystemClock.elapsedRealtime()`, which the user or the network cannot move. The stages are: the naming's own wait, the moments the weight and the rate came in, the frame that began the steady weight read, drawing the QR, and the time between analysed frames against one frame's own work. A sale whose QR was already up when it began counts as 0 ms. A sale that was never named is left out.

## The problem, in official numbers

- 75.5 lakh street vendors have taken over 1.12 crore PM SVANidhi loans worth over Rs 17,800 crore. 55 lakh of them are onboarded digitally, so about 20 lakh are not ([PIB, 30 May 2026](https://pib.gov.in/PressReleasePage.aspx?PRID=2267102)).
- The scheme pays for a digital record: cashback up to Rs 1,600 a year, and a UPI-linked RuPay credit card up to Rs 30,000 once the second loan is repaid (same release).
- At the cart the vendor works out weight times rate in the rush. The customer types the amount into a static QR, which invites wrong amounts and fake payment screenshots ([Times of India, 14 Oct 2025](https://timesofindia.indiatimes.com/city/lucknow/man-cheats-vendor-with-fake-upi-sms/articleshow/124536382.cms)).
- Vendors rent a speaker just to hear a payment land: Google Pay's SoundPod costs Rs 499 plus Rs 125 a month, or Rs 1,499 a year ([Google Pay help](https://support.google.com/pay-offline-merchants/answer/15593560)). Paytm alone has its Soundbox at 1.57 crore storefronts on subscription ([Q1 FY27 datapack, 20 Jul 2026](https://paytm.com/document/ir/financial-results/fy2026-27/Paytm_Q1_FY27_Agent_Datapack.md)).
- Cash sales leave no record at all.

## What the phone does

| Phone part | At the cart |
|---|---|
| Camera | names the produce; reads the weight off the scale's display |
| On-device AI | the produce model and the digit reader, both in ONNX Runtime, offline |
| Location, approximate | the nearest reporting mandi's latest rate, as a guide beside the vendor's own |
| Speaker | says the total, then "payment received", in Hindi |
| Notifications | hear the UPI credit land and mark the sale paid when the amount is exact |
| Screen | the exact-amount UPI QR, the day's and the month's sales record |

## Round 1 results on real photos (laptop CPU, zero spend)

| Step | Real input | Result |
|---|---|---|
| Produce recognition | 3,000 held-out market photos of 15 vegetables (Vegetable Image Dataset, Ahmed et al. 2021) | 2997 correct, 99.90% (95% CI 99.71-99.97); 16 ms a photo |
| Display reading, Qwen3.5-0.8B | 204 real shop displays with the dataset's own digit labels (seven segment display dataset, CC0) | 145 of 204 (71.1%, 95% CI 64.5-76.9) exact; 2.7 s a photo |
| Scale reading, Qwen3.5-0.8B | 5 real shop and market scales (Wikimedia Commons) | 4 of 5 weights read exactly |
| Whole loop | a real tomato photo and a real fruit-and-vegetable scale photo (picture above) | Tomato (100%), 1.915 kg read off the scale, today's Agmarknet mandi rate Rs 10.00/kg (Bassi APMC, 10/12/2026), total Rs 19.15, exact-amount UPI QR; 25.6 s on a laptop CPU |

## The Round 1 pipeline in 30 seconds

1. Look at the picture at the top. The tomato is a held-out photo from the Vegetable Image Dataset; the scale is a real fruit-and-vegetable checkout scale (Wikimedia Commons, CC BY-SA 4.0).
2. Tarazu named the tomato, read the weight off the scale's own display, took today's official mandi rate for tomato in Rajasthan (Agmarknet, the vendor's own rate replaces it in the app), and made the UPI QR for that exact amount.
3. To run it yourself: `pip install -r requirements.txt`, then `python tarazu.py --scale examples/shop_scale_hong_kong.jpg --produce examples/tomato_kaggle_test_1001.jpg --mandi-cache examples/mandi_rajasthan_20261211.json`. For a price-computing scale that shows rate and total too, try `--scale examples/market_scale_india.jpg`: Tarazu checks rate times weight against the scale's own total and asks the vendor to confirm when they disagree.

The QR in the examples carries `VENDOR-UPI-ID`, so no one can pay a stranger by mistake. The vendor's own UPI ID goes in `--vpa`.

## Sources and licences

- Vegetable Image Dataset, Kaggle misrakahmed/vegetable-image-dataset, CC BY-SA 4.0: Ahmed MI, Mamun SM, Asif AUZ. DCNN-based vegetable image classification using transfer learning: a comparative study. ICCCSP 2021, IEEE, pp. 235-243.
- seven segment display dataset YOLOV5, Kaggle loclaurote/seven-segment-display-dataset-yolov5, CC0 1.0 (shelf price displays, Intermarche Retail France).
- examples/market_scale_india.jpg: "Weighing Machine In Market" by Bhaskaranaidu, Wikimedia Commons, CC BY-SA 3.0, https://commons.wikimedia.org/wiki/File:Weighing_Machine_In_Market.jpg
- examples/shop_scale_hong_kong.jpg: "HK SW Sheung Wan Queen's Road West shop QDAMA digital scale November 2020 SS2" by MARSOUCHIMDA 2300FA, Wikimedia Commons, CC BY-SA 4.0, https://commons.wikimedia.org/wiki/File:HK_SW_%E4%B8%8A%E7%92%B0_Sheung_Wan_%E7%9A%87%E5%90%8E%E5%A4%A7%E9%81%93%E8%A5%BF_Queen%27s_Road_West_shop_%E9%8C%A2%E5%A4%A7%E5%AA%BD_QDAMA_digital_scale_November_2020_SS2.jpg
- docs/ (the demo video page): the video is made from the photos above and the run's own outputs by demo_video.py; video and page CC BY-SA 4.0. Handwriting font: Caveat, SIL Open Font License 1.1.
- examples/tomato_kaggle_test_1001.jpg: Vegetable Image Dataset test split, CC BY-SA 4.0 (Ahmed et al. 2021).
- Mandi prices: Agmarknet daily prices, data.gov.in open API (resource 9ef84268-d588-465a-a308-a864a43d0070). Mandi places: GeoNames India gazetteer (geonames.org), CC BY 4.0.
- Models: timm mobilenetv3_large_100.ra_in1k (Apache 2.0); Qwen3.5-0.8B (Apache 2.0), Round 1 only. The scale reader is YOLO11n trained with Ultralytics from its COCO weights; Ultralytics is AGPL-3.0, so the trained reader file (android/app/src/main/assets/sevenseg_reader.onnx) is shared under AGPL-3.0.
- App libraries: ONNX Runtime (MIT), CameraX and AndroidX (Apache 2.0), ZXing (Apache 2.0).
- Our code: MIT licence.
