# Tarazu: the street vendor's own phone becomes the cashier at the cart

Point the phone at the cart. Tarazu names the vegetable, reads the vendor's own digital scale, speaks the total, shows a UPI QR for the exact amount, and keeps every sale (UPI or cash) on record for the vendor's next loan. No new hardware. Every model is small enough to run on the phone, offline at the cart.

iQOO Builders Cup, India Edition · FinTech and Commerce · team Scholar Scribe

![Tarazu on a real tomato photo and a real shop scale](results/result_c024_HK_SW____Sheung_Wan_______Queen_s_R.png)

[Watch the 45-second demo](https://naivedhya27-cmyk.github.io/tarazu/): the real photos, what Tarazu reads, and the QR.

## The problem, in official numbers

- 75.5 lakh street vendors have taken over 1.12 crore PM SVANidhi loans worth over Rs 17,800 crore. 55 lakh of them are onboarded digitally, so about 20 lakh are not ([PIB, 30 May 2026](https://pib.gov.in/PressReleasePage.aspx?PRID=2267102)).
- The scheme pays for a digital record: cashback up to Rs 1,600 a year, and a UPI-linked RuPay credit card up to Rs 30,000 once the second loan is repaid (same release).
- At the cart the vendor works out weight times rate in the rush. The customer types the amount into a static QR, which invites wrong amounts and fake payment screenshots ([Times of India, 14 Oct 2025](https://timesofindia.indiatimes.com/city/lucknow/man-cheats-vendor-with-fake-upi-sms/articleshow/124536382.cms)).
- Vendors rent a speaker just to hear a payment land: Google Pay's SoundPod costs Rs 499 plus Rs 125 a month, or Rs 1,499 a year ([Google Pay help](https://support.google.com/pay-offline-merchants/answer/15593560)). Paytm alone reports 1.37 crore merchant device subscriptions ([Q2 FY26 earnings release](https://paytm.com/document/ir/financial-results/Earnings-Release_FY26-Q2-INR.pdf)).
- Cash sales leave no record at all.

## What the phone does

| Phone part | At the cart |
|---|---|
| Camera | names the produce; reads the scale's display: the weight, and the rate and total on price-computing scales |
| On-device AI | a 4.2 M-parameter produce model and a small Qwen3.5 vision-language model, both offline |
| Microphone | the vendor says the day's rates once ("tamatar chalis rupaye kilo") |
| Speaker | says the total, then "payment received" |
| Notifications | hear the UPI credit land and mark the sale paid |
| Screen | the exact-amount UPI QR, the day's and the month's sales record |

## Results on real photos (laptop CPU, zero spend)

| Step | Real input | Result |
|---|---|---|
| Produce recognition | 3,000 held-out market photos of 15 vegetables (Vegetable Image Dataset, Ahmed et al. 2021) | 2997 correct, 99.90% (95% CI 99.71-99.97); 16 ms a photo |
| Display reading, Qwen3.5-0.8B | 204 real shop displays with the dataset's own digit labels (seven segment display dataset, CC0) | 145 of 204 (71.1%, 95% CI 64.5-76.9) exact; 2.7 s a photo |
| Scale reading, Qwen3.5-0.8B | 5 real shop and market scales (Wikimedia Commons) | 4 of 5 weights read exactly |
| Whole loop | a real tomato photo and a real fruit-and-vegetable scale photo (picture above) | Tomato (100%), 1.915 kg read off the scale, today's Agmarknet mandi rate Rs 10.00/kg (Bassi APMC, 10/12/2026), total Rs 19.15, exact-amount UPI QR; 25.6 s on a laptop CPU |

## See it in 30 seconds

1. Look at the picture at the top. The tomato is a held-out photo from the Vegetable Image Dataset; the scale is a real fruit-and-vegetable checkout scale (Wikimedia Commons, CC BY-SA 4.0).
2. Tarazu named the tomato, read the weight off the scale's own display, took today's official mandi rate for tomato in Rajasthan (Agmarknet, the vendor's own rate replaces it in the app), and made the UPI QR for that exact amount.
3. To run it yourself: `pip install -r requirements.txt`, then `python tarazu.py --scale examples/shop_scale_hong_kong.jpg --produce examples/tomato_kaggle_test_1001.jpg --mandi-cache examples/mandi_rajasthan_20261211.json`. For a price-computing scale that shows rate and total too, try `--scale examples/market_scale_india.jpg`: Tarazu checks rate times weight against the scale's own total and asks the vendor to confirm when they disagree.

The QR in the examples carries `VENDOR-UPI-ID`, so no one can pay a stranger by mistake. The vendor's own UPI ID goes in `--vpa`.

## On the iQOO 16

- The iQOO 16 runs a Snapdragon 8 Elite Extreme Gen 6 with 12 or 16 GB RAM ([GSMArena](https://www.gsmarena.com/vivo_iqoo_16_5g-14976.php)). Qualcomm AI Hub already lists Qwen3.5-0.8B and 2B for Snapdragon phones, the Samsung Galaxy S25 and S26 ([AI Hub](https://aihub.qualcomm.com/models/qwen3_5_0_8b)), so the scale reader is made for a Snapdragon phone's NPU.
- The produce model is MobileNetV3-Large with a 15-class head. It runs every frame. The vision-language model runs only when the scale reading is steady, to save battery and heat.
- The Android app we build in Round 2 uses CameraX for the stand-mounted camera, on-device speech for rates, TextToSpeech for totals, a notification listener for payment alerts, and a UPI intent for the exact-amount QR. Only the payment itself needs the network.

## Sources and licences

- Vegetable Image Dataset, Kaggle misrakahmed/vegetable-image-dataset, CC BY-SA 4.0: Ahmed MI, Mamun SM, Asif AUZ. DCNN-based vegetable image classification using transfer learning: a comparative study. ICCCSP 2021, IEEE, pp. 235-243.
- seven segment display dataset YOLOV5, Kaggle loclaurote/seven-segment-display-dataset-yolov5, CC0 1.0 (shelf price displays, Intermarche Retail France).
- examples/market_scale_india.jpg: "Weighing Machine In Market" by Bhaskaranaidu, Wikimedia Commons, CC BY-SA 3.0, https://commons.wikimedia.org/wiki/File:Weighing_Machine_In_Market.jpg
- examples/shop_scale_hong_kong.jpg: "HK SW Sheung Wan Queen's Road West shop QDAMA digital scale November 2020 SS2" by MARSOUCHIMDA 2300FA, Wikimedia Commons, CC BY-SA 4.0, https://commons.wikimedia.org/wiki/File:HK_SW_%E4%B8%8A%E7%92%B0_Sheung_Wan_%E7%9A%87%E5%90%8E%E5%A4%A7%E9%81%93%E8%A5%BF_Queen%27s_Road_West_shop_%E9%8C%A2%E5%A4%A7%E5%AA%BD_QDAMA_digital_scale_November_2020_SS2.jpg
- docs/ (the demo video page): the video is made from the photos above and the run's own outputs by demo_video.py; video and page CC BY-SA 4.0. Handwriting font: Caveat, SIL Open Font License 1.1.
- examples/tomato_kaggle_test_1001.jpg: Vegetable Image Dataset test split, CC BY-SA 4.0 (Ahmed et al. 2021).
- Mandi prices: Agmarknet daily prices, data.gov.in open API (resource 9ef84268-d588-465a-a308-a864a43d0070).
- Models: timm mobilenetv3_large_100.ra_in1k (Apache 2.0); Qwen3.5-0.8B (Apache 2.0).
- Our code: MIT licence.

