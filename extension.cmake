gufo_extension_target(
  NAME gufo_nemochonk
  SOURCES src/extension.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
gufo_extension_target(
  NAME gufo_nemochonk_text
  SOURCES
    src/provider.cpp
    src/runner.cpp
    src/text.cpp
    src/vision_pre.cpp
    third_party/inkling2/json.cpp
    third_party/inkling2/pretokenizer.cpp
    third_party/inkling2/unicode.cpp
    third_party/inkling2/unicode_tables.cpp
  LINK_LIBRARIES gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip
)
if(TARGET gufo_nemochonk_text)
  gufo_extension_hip_sources(gufo_nemochonk_text SOURCES src/engine.hip src/vision.hip)
  target_link_libraries(gufo_nemochonk_text PRIVATE roc::hipblas roc::hipblaslt)
endif()
