FREEKO Image Service(MVP)

This repository contains the image processing service developed for the FREEKO freelancer platform .  
The service handles profile image upload, validation, and normalization during the user onboarding process.

Its primary goal is to ensure profile image quality and consistency  before the data is used by downstream systems such as search, ranking, and RAG-based matching.

---

FEATURES

- Profile image upload via REST API
- Human face validation (non-human images are rejected)
- Image normalization pipeline:
  - Center crop
  - Resize to 512×512
  - Contrast enhancement (CLAHE)
  - Sharpening
- Image quality metrics:
  - Blur score
  - Brightness score
- Returns processed image URL for frontend preview and storage

---

Why This Service Matters ?

RAG-based search and matching systems rely on clean and reliable data.  
If profile images are inconsistent, low quality, or non-human, downstream systems may produce unreliable results.

This service acts as a data quality gate during onboarding by ensuring that:
- Only human profile images enter the system
- All images follow a consistent visual standard



