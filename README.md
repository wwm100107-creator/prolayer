<div align="center">

# ProLayer — Local-First AI Image Layer Decomposer

**Decompose flat raster images into editable objects, typography, multiply shadows, and inpainted backgrounds — exported directly to native PSD, SVG, PNG, or ZIP.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Backend-Python%203.12%20%2F%20PyTorch-3776ab?style=flat-square&logo=python&logoColor=white)](backend/requirements.txt)
[![TypeScript](https://img.shields.io/badge/Frontend-TypeScript%20%2F%20Vite-3178c6?style=flat-square&logo=typescript&logoColor=white)](frontend/package.json)
[![Exports](https://img.shields.io/badge/Export-PSD%20%7C%20SVG%20%7C%20PNG%20%7C%20ZIP-10b981?style=flat-square)](frontend/src/exporter.ts)
[![Last Commit](https://img.shields.io/github/last-commit/wwm100107-creator/prolayer?style=flat-square&color=8b5cf6)](https://github.com/wwm100107-creator/prolayer/commits/main)

*English Executive Overview below · Full Vietnamese technical documentation follows after the divider.*

</div>

## Overview & Key Highlights

- **Multi-Model Local Vision Pipeline:** Orchestrates SAM 2, ViTMatte, Mask2Former, Depth Anything, CLIP, LaMa, Stable Diffusion inpainting, EasyOCR + TrOCR, and VTracer on a local NVIDIA GPU via FastAPI (`backend/app/`).
- **True Editable Layer Reconstruction:** Separates foreground objects by depth order, completes occluded regions, extracts editable text layers, isolates physics-based multiply shadows, and inpaints clean background plates.
- **Interactive Studio & Design-Tool Exports:** Edit layers live on a TypeScript + Fabric.js canvas (`frontend/src/editor.ts`) and export production-ready `.psd` (`ag-psd`), vectorized `.svg`, lossless `.png`, or bundled `.zip` archives.
- **Hybrid Local / Remote Workflow:** Run locally via `setup.ps1` + `run.ps1`, or bridge a Vercel-hosted frontend to your GPU machine securely over Tailscale Funnel (`run-public.ps1`).

---

# ProLayer

Web tách một ảnh phẳng thành các layer chỉnh sửa được: phần tử, chữ, bóng đổ và nền đã vá. Xuất ra PSD, SVG, PNG hoặc ZIP. Giao diện chạy trên Vercel, AI chạy trên GPU của máy qua server Python.

## Chạy trên máy

Cần Windows, GPU NVIDIA, Python 3.12, `uv` và Node.js.

```bash
powershell -ExecutionPolicy Bypass -File setup.ps1
```

```bash
powershell -ExecutionPolicy Bypass -File run.ps1
```

Mở http://127.0.0.1:8000. Lần chạy đầu tải thêm model khoảng 6,5GB vào `~/.cache`.

## Dùng qua web trên Vercel

Vercel chỉ chứa giao diện, vì backend cần GPU và PyTorch. Máy có GPU phải bật và chạy:

```bash
powershell -ExecutionPolicy Bypass -File run-public.ps1
```

Script mở backend ra Internet qua Tailscale Funnel và in mã truy cập, nhập mã đó trên web khi được hỏi. Mã nằm ở `~/.cache/prolayer/access-key.txt`, xóa file rồi chạy lại để đổi mã.

| Cấu hình | Nơi đặt | Ý nghĩa |
| --- | --- | --- |
| `VITE_API_BASE` | Biến môi trường trên Vercel | Địa chỉ HTTPS của backend |
| `PROLAYER_ACCESS_KEY` | Máy chạy backend | Bắt buộc với mọi thao tác dùng GPU |
| `PROLAYER_ORIGINS` | Máy chạy backend | Các địa chỉ web được phép gọi API |

Tắt đường hầm:

```bash
tailscale funnel reset
```

## Cấu trúc

| Phần | Vai trò |
| --- | --- |
| `backend/app/models.py` | Nạp SAM 2, ViTMatte, LaMa, Mask2Former, Depth Anything, CLIP, Stable Diffusion, EasyOCR, TrOCR; điều phối GPU |
| `backend/app/scene.py` | Nhận diện vật thể trong ảnh chụp, đặt tên layer, xếp thứ tự theo độ sâu |
| `backend/app/recognise.py` | Đặt tên cho vật chưa có tên bằng CLIP và danh sách khoảng 200 vật |
| `backend/app/complete.py` | Vẽ lại phần vật thể bị che bằng Stable Diffusion inpainting |
| `backend/app/pipeline.py` | Từ mask ra layer RGBA: trimap, matting, vá nền, khử nhiễm màu, phân rã cả ảnh |
| `backend/app/text.py` | Đọc chữ bằng hai bộ đọc (EasyOCR cho dấu tiếng Việt, TrOCR cho chữ tiêu đề đậm), khớp font, xóa chữ khỏi ảnh |
| `backend/app/shadow.py` | Tìm bóng đổ, tách thành layer multiply |
| `backend/app/vector.py` | Vector hóa layer màu phẳng bằng VTracer |
| `backend/app/main.py` | API HTTP, mã truy cập, CORS, quản lý phiên |
| `frontend/src/editor.ts` | Canvas Fabric.js, công cụ chọn, layer chữ |
| `frontend/src/exporter.ts` | Xuất PSD (ag-psd), SVG, PNG, ZIP |

Đổi model bằng biến môi trường `PROLAYER_SAM2`, `PROLAYER_VITMATTE`, `PROLAYER_PANOPTIC`, `PROLAYER_DEPTH`, `PROLAYER_RECOGNISER`, `PROLAYER_PAINTER` và `PROLAYER_LINE_READER`, ví dụ `facebook/sam2.1-hiera-small` nếu cần nhẹ hơn.

## Giới hạn hiện tại

- Ảnh thiết kế phẳng: tấm nền nằm dưới, hình vẽ nằm trên; hình chữ nhật hoặc elip bị khuyết một phần thì nằm dưới vật lấp chỗ khuyết đó. Ảnh chụp: xếp theo độ sâu, vật ở gần nằm trên.
- Một hình đều màu bị vật khác cắt thành nhiều mảnh được ghép lại thành một layer và lấp kín phần bị che. Hai hình giống hệt nhau cùng nằm trên một tấm nền (như hai bong bóng thoại) vẫn là hai layer.
- Ảnh minh họa hoặc thiết kế trên nền phẳng cho kết quả tốt nhất: mọi phần khác màu nền đều thành layer, nền được dựng lại sạch. Chữ, biểu tượng và biểu đồ in trên một tấm thẻ trơn được nhấc thành layer riêng nằm trên thẻ, kể cả khi SAM khoanh chúng chung với thẻ. Nhân vật có thể bị chia thành vài layer khi bị vật khác che ngang.
- Ảnh chụp được tách theo vật nguyên vẹn và đặt tên theo 133 loại vật quen thuộc (người, xe, cốc, mèo, bàn…). Vật không có trong danh sách được tách khi nổi hẳn lên so với chỗ nó nằm, như cái đĩa trên bàn, hoặc khi nằm phẳng nhưng có viền sắc nét và được nhận diện chắc chắn, như đồng xu; đồ vật khác xếp sát vào tường hoặc kệ thì vẫn nằm chung với nền. Mức "Chi tiết" chia tiếp mỗi vật thành từng phần. Vật bị bỏ sót có thể chọn bằng công cụ bên trái.
- Layer chữ luôn hiển thị đúng pixel gốc. Chỉ khi sửa nội dung trong ô "Nội dung chữ" mới đổi sang font gần giống nhất, được kéo giãn cho vừa khổ chữ cũ.
- Chữ tiêu đề đậm được đọc bằng TrOCR, dấu tiếng Việt lấy từ EasyOCR. Sau đó mỗi nguyên âm được vẽ thử với từng dấu trong font đã khớp và giữ dấu trùng với nét mực thật (KHUYÉN thành KHUYẾN, GI thành GÌ). Khi font khớp kém hoặc chữ quá nhỏ thì giữ nguyên cách đọc; sửa trong ô nội dung.
- Phần bị che của một vật được vẽ lại bằng Stable Diffusion: vật được đặt riêng trên nền trơn, model vẽ tiếp theo tên vật, rồi SAM khoanh lại phần thuộc về vật. Tối đa 6 vật mỗi ảnh, mỗi vật thêm khoảng 2 giây. Phần đang nhìn thấy không bị sửa. Hình tròn, elip (đĩa, bánh xe), hình chữ nhật và các tấm nền phẳng được hoàn thiện bằng hình học vì chính xác hơn.
- Phần vẽ lại là phỏng đoán hợp lý, không phải sự thật: chi tiết bị khuất hoàn toàn như bàn tay hay khuôn mặt có thể sai. Vật bị cắt bởi mép ảnh chưa được vẽ tiếp.
- Tên layer chỉ được đặt khi model chắc chắn; vật không chắc giữ tên "Vật thể" hoặc "Phần tử".
- Vá nền với lỗ rất lớn trên ảnh chụp giữ đúng màu xung quanh nhưng có thể bị nhòe, vì LaMa không vẽ lại được chi tiết đã bị che.
- Bóng đổ dùng mô hình vật lý, không phải mạng đã huấn luyện: tốt trên nền phẳng hoặc ít họa tiết, và tự bỏ qua trên nền nhiều vân như gỗ. Trên nền thiết kế đồng màu, bóng mềm được đọc thẳng từ màu nền và chạy tiếp một đoạn ngắn vào dưới vật đổ bóng. Bóng đổ lên một tấm thẻ hoặc hình trơn khác cũng được tách vào layer bóng của vật đổ bóng, và thẻ bên dưới lấy lại màu gốc. Bóng có màu khác đen (như nâu) chỉ được tách gần đúng.
- OCR có thể sai dấu tiếng Việt; bấm đúp layer chữ để sửa. Font chỉ khớp trong 18 kiểu phổ biến của Windows.
- Dải tiêu đề nằm khít trên một tấm thẻ được kéo dài theo tấm thẻ khi cả hai cùng bị che. Ảnh chụp có bầu trời trơn được nhận ra qua hạt nhiễu của máy ảnh trên nền trời và vân chi tiết ở phần còn lại: nền trời vẫn được dựng lại trơn, nhưng vật giữ viền mềm như ảnh chụp và không bị coi là hình vẽ phẳng.
- SVG: hình phẳng thành vector, chữ giữ là chữ; ảnh chụp, bóng đổ và nền được nhúng dưới dạng ảnh.
