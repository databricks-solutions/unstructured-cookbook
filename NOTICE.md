Copyright (2026) Databricks, Inc.
This Software includes software developed at Databricks (https://www.databricks.com/) and its use is subject to the included LICENSE file.

Dependencies are grouped below by license.
The full text of each license is available via the link in the section header.

MIT License

This Software contains code from the following open source projects, licensed under the MIT license (https://opensource.org/licenses/MIT).

Package: fastapi
Project URL: https://github.com/fastapi/fastapi
Copyright: Copyright (c) 2018 Sebastián Ramírez

Package: pydantic
Project URL: https://github.com/pydantic/pydantic
Copyright: Copyright (c) 2017 to present Pydantic Services Inc. and individual contributors.

Package: opencv-python-headless
Project URL: https://github.com/opencv/opencv-python
Copyright: Copyright (c) Olli-Pekka Heinisuo

Package: setuptools
Project URL: https://github.com/pypa/setuptools
Copyright: Python Packaging Authority (author per pyproject.toml; the LICENSE file has no copyright line)

Package: react, react-dom
Project URL: https://github.com/facebook/react
Copyright: Copyright (c) Meta Platforms, Inc. and affiliates.

Package: react-router-dom
Project URL: https://github.com/remix-run/react-router
Copyright: Copyright (c) React Training LLC 2015-2019; Copyright (c) Remix Software Inc. 2020-2021; Copyright (c) Shopify Inc. 2022-2023

Package: vite
Project URL: https://github.com/vitejs/vite
Copyright: Copyright (c) 2019-present, VoidZero Inc. and Vite contributors

Package: @vitejs/plugin-react
Project URL: https://github.com/vitejs/vite-plugin-react
Copyright: Copyright (c) 2019-present, Yuxi (Evan) You and Vite contributors

Package: @types/react, @types/react-dom
Project URL: https://github.com/DefinitelyTyped/DefinitelyTyped
Copyright: Copyright (c) Microsoft Corporation (per the @types/react LICENSE; definition-file contributors hold their own copyrights)

BSD 3-Clause License

This Software contains code from the following open source projects, licensed under the BSD 3-Clause license (https://opensource.org/licenses/BSD-3-Clause).

Package: uvicorn
Project URL: https://github.com/encode/uvicorn
Copyright: Copyright (c) 2017-present, Encode OSS Ltd (https://www.encode.io/)

Package: numpy
Project URL: https://github.com/numpy/numpy
Copyright: Copyright (c) 2005-2026, NumPy Developers.

Package: pandas
Project URL: https://github.com/pandas-dev/pandas
Copyright: Copyright (c) 2008-2011, AQR Capital Management, LLC, Lambda Foundry, Inc. and PyData Development Team; Copyright (c) 2011-2026, Open source contributors.

Package: torch
Project URL: https://github.com/pytorch/pytorch
Copyright: Copyright (c) 2016- Facebook, Inc (Adam Paszke) and the PyTorch contributors listed in the LICENSE file

Package: torchvision
Project URL: https://github.com/pytorch/vision
Copyright: Copyright (c) Soumith Chintala 2016

Package: soundfile
Project URL: https://github.com/bastibe/python-soundfile
Copyright: Copyright (c) 2013, Bastian Bechtold

Apache License 2.0

This Software contains code from the following open source projects, licensed under the Apache 2.0 license (https://www.apache.org/licenses/LICENSE-2.0).

Package: python-multipart
Project URL: https://github.com/Kludex/python-multipart
Copyright: Andrew Dunham and contributors (author per pyproject.toml; the LICENSE file has no copyright line)

Package: databricks-sdk
Project URL: https://github.com/databricks/databricks-sdk-py
Copyright: Copyright 2023 Databricks, Inc. All rights reserved.

Package: requests
Project URL: https://github.com/psf/requests
Copyright: Copyright 2019 Kenneth Reitz

Package: mlflow
Project URL: https://github.com/mlflow/mlflow
Copyright: Copyright 2018 Databricks, Inc. All rights reserved.

Package: transformers
Project URL: https://github.com/huggingface/transformers
Copyright: Copyright 2018- The Hugging Face team. All rights reserved.

Package: typescript
Project URL: https://github.com/microsoft/TypeScript
Copyright: Microsoft Corporation (per NOTICE.txt; the LICENSE file has no copyright line)

ISC License

This Software contains code from the following open source projects, licensed under the ISC license (https://opensource.org/licenses/ISC).

Package: librosa
Project URL: https://github.com/librosa/librosa
Copyright: Copyright (c) 2013--2026, librosa development team.

MIT-CMU License

This Software contains code from the following open source projects, licensed under the MIT-CMU license (https://github.com/python-pillow/Pillow/blob/main/LICENSE).

Package: pillow
Project URL: https://github.com/python-pillow/Pillow
Copyright: Copyright (c) 1997-2011 by Secret Labs AB; Copyright (c) 1995-2011 by Fredrik Lundh and contributors; Copyright (c) 2010 by Jeffrey 'Alex' Clark and contributors

SIL Open Font License 1.1

This Software loads the following fonts from Google Fonts, licensed under the SIL Open Font License 1.1 (https://openfontlicense.org).

Font: DM Sans
Project URL: https://github.com/googlefonts/dm-fonts
Copyright: Copyright 2014 The DM Sans Project Authors (https://github.com/googlefonts/dm-fonts)

Font: DM Mono
Project URL: https://github.com/googlefonts/dm-mono
Copyright: Copyright 2020 The DM Mono Project Authors (https://www.github.com/googlefonts/dm-mono)

Models

The model_setup notebooks download the following models from Hugging Face into the user's workspace. The weights are not included in this repository.

Model: openai/clip-vit-large-patch14
Project URL: https://huggingface.co/openai/clip-vit-large-patch14
License: MIT (https://github.com/openai/CLIP/blob/main/LICENSE)
Copyright: Copyright (c) 2021 OpenAI

Model: laion/clap-htsat-unfused
Project URL: https://huggingface.co/laion/clap-htsat-unfused
License: Apache License 2.0 (Hugging Face model card)

Model: openai/whisper-large-v3
Project URL: https://huggingface.co/openai/whisper-large-v3
License: Apache License 2.0 (Hugging Face model card)

Sample data

The sample files the notebooks run on are not distributed in this repository (only their manifests, under `data/`). Each one comes from a public source under
a public domain, CC0 or CC BY license; `DATA_SOURCES.md` lists the source, the license and the required attribution for each file:

- AMI Meeting Corpus, University of Edinburgh, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Excerpted and resampled.
- Touvron et al., "LLaMA: Open and Efficient Foundation Language Models", arXiv:2302.13971, CC BY 4.0.
- Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", arXiv:2201.11903, CC BY 4.0.
- FSD50K (Fonseca et al., Zenodo 4060432): 14 CC0 and 6 CC BY 3.0 clips from Freesound (full list in `data/sound_effects/_manifest_fsd50k.json`). CC BY 3.0 clips (http://creativecommons.org/licenses/by/3.0/):
  - "ANGRY DOG BARK SNARL Flat.wav" by Jaylew1987, https://freesound.org/s/260776/, CC BY 3.0 (file `bark_260776.wav`)
  - "Cool Alert Siren Long.mp3" by spoonsandlessspoons, https://freesound.org/s/361333/, CC BY 3.0 (file `siren_361333.wav`)
  - "Knock On the Door" by kramsttop, https://freesound.org/s/170902/, CC BY 3.0 (file `knock_170902.wav`)
  - "churchBellTapeFails.wav" by nicStage, https://freesound.org/s/1471/, CC BY 3.0 (file `church_bell_1471.wav`)
  - "wine bottle break 1.wav" by Tomlija, https://freesound.org/s/98054/, CC BY 3.0 (file `shatter_98054.wav`)
  - "Birds flapping wingsEQed.wav" by juskiddink, https://freesound.org/s/65880/, CC BY 3.0 (file `chirp_and_tweet_65880.wav`)
- NASA Science PowerPoint deck: Courtesy NASA/JPL-Caltech (JPL Image Use Policy). No NASA or JPL endorsement is implied.
- Kaggle "Fake W-2 (US Tax Form) Dataset" (synthetic, no real PII): CC0.
- VOA Learning English, LibriVox, Internet Archive (Prelinger Archives): public domain; credit given as courtesy.

Support

Databricks does not offer official support for Databricks Solutions and its repository.
For any issue with this assets or the demos installed, please open an issue using github and the team will have a look on a best effort basis.
