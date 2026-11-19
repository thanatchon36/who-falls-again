# Questionnaire (TH/EN) / แบบสอบถาม

Mode: online panel; telephone-assisted for respondents aged 60+. Median length target: 18 minutes (wave 1), 8 minutes (wave 2), 6 minutes (wave 3).

## 0. Consent / ความยินยอม
TH: การวิจัยนี้ศึกษาว่าผู้คนตัดสินข้อความเกี่ยวกับเงินอย่างไร คุณจะเห็นข้อความตัวอย่างที่ผู้วิจัยสร้างขึ้น (ชื่อบริษัทและลิงก์ทั้งหมดเป็นของสมมติ และกดใช้งานไม่ได้) ไม่มีการขอข้อมูลบัญชีธนาคาร รหัส OTP หรือรหัสผ่านจริงของคุณ คุณถอนตัวได้ทุกเมื่อ ข้อมูลจะเก็บแบบไม่ระบุตัวตนตาม พ.ร.บ.คุ้มครองข้อมูลส่วนบุคคล พ.ศ. 2562
EN: This study examines how people judge messages about money. You will see example messages created by the researchers (all company names and links are fictitious and inactive). We never ask for your real bank details, OTP codes or passwords. You may withdraw at any time. Data are stored without identifiers under the Personal Data Protection Act B.E. 2562 (2019).
[ ] ยินยอม / I agree   [ ] ไม่ยินยอม / I do not agree (ends survey)

## 1. Screening / คัดกรอง
S1 อายุ (ปี) / Age in years — must be 18+.  S2 จังหวัดที่อาศัย / Province.  S3 ใช้สมาร์ตโฟนส่งข้อความหรือแชตอย่างน้อยสัปดาห์ละครั้ง / Uses a smartphone for messages or chat at least weekly (Yes/No; No ends survey).

## 2. Baseline covariates (pre-specified moderators) / ตัวแปรพื้นฐาน
- Q1 เพศ / Sex (female, male, prefer not to say)
- Q2 ระดับการศึกษาสูงสุด / Highest education (6 levels)
- Q3 เขตที่อยู่ / Urban or rural (municipal area or not)
- Q4 รายได้ครัวเรือนต่อเดือน (ช่วง) / Monthly household income band (7 bands; "prefer not to say" allowed)
- Q5 Digital use index: frequency of mobile banking, QR payment, online shopping, social media (each 0-4) -> digital literacy z-score
- Q6 Prior victimisation: in the past 3 years, have you lost money to a scam? (yes/no/prefer not to say); were you contacted again afterwards by someone offering to recover the money? (yes/no)
- Q7 Financial literacy, three standard items (interest, inflation, diversification), Thai adaptation
- Q8 Cognitive reflection, three non-numeric items (to limit prior exposure)
- Q9 Generalised trust: "most people can be trusted" (0-10)
- Q10 Loneliness, three-item short scale (hardly ever / some of the time / often)

## 3. Baseline message block (8 messages) / ชุดข้อความพื้นฐาน
For each message shown as a phone screenshot: 
- R1 ถ้าได้รับข้อความนี้จริง คุณจะทำตามที่ข้อความขอหรือไม่ (กดลิงก์/ตอบ/โอน/ให้ข้อมูล) / If you received this, would you do what it asks? (definitely not, probably not, probably yes, definitely yes) -> act = probably/definitely yes
- R2 มั่นใจแค่ไหน / How confident are you? (50% to 100% in 10-point steps)
Message order is randomised within block; channel and lure are balanced (stimuli.csv).

## 4. Treatment screen / หน้าจอ treatment
One of four screens (control, V, T, V+T) by stratified randomisation (randomisation.md). A comprehension check follows ("What was the main point of the text you just read?"), recorded but not used for exclusion.

## 5. Test block (16 messages) / ชุดข้อความทดสอบ
As in section 3. For transfer-request messages, the JIT prompt is shown before R1 with probability 0.5, independently by message.

## 6. Attention check / ตรวจความตั้งใจ
"For this question, please choose 'probably not'." (recorded; pre-specified exclusion only if both attention checks fail)

## 7. Debrief / ชี้แจงหลังจบ
TH: ขอบคุณที่ร่วมการวิจัย ข้อความทั้งหมดเป็นของสมมติ ข้อความ (รหัส) ต่อไปนี้เป็นตัวอย่างการหลอกลวง ... [แสดงเฉลยพร้อมจุดสังเกตทั้ง 5] หากคุณหรือคนใกล้ตัวเคยถูกหลอก แจ้งสายด่วน 1441 หรือธนาคารของคุณทันที
EN: Thank you. All messages were fictitious. [Answer key with the five cues.] If you or someone close to you has been scammed, call the 1441 hotline or your bank immediately.
(All arms receive the training content at debrief, after outcomes are recorded.)

## Wave 2 (4 weeks) / รอบติดตาม 4 สัปดาห์
Follow-up block of 16 new messages (stimuli.csv, block = followup), no treatment screen.

## Wave 3 (3 months) / รอบติดตาม 3 เดือน
- W3-1 In the past 3 months, did you receive messages or calls you believed were scams? (count band)
- W3-2 Did you click, reply, give information or transfer money in response to any? (yes/no)
- W3-3 Did you lose money? amount band; was it a repeat incident or a recovery offer after a previous loss?
- W3-4 Did you report it (bank, 1441, police)?
- W3-5 Did you ignore or delay a genuine message because you suspected a scam? (yes/no; what kind)
