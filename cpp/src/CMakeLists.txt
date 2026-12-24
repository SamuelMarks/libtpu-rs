add_library(libtpu_cpp STATIC
    libtpu.cpp
)

target_include_directories(libtpu_cpp PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(libtpu_cpp PRIVATE ${STRICT_WARN_FLAGS} ${COVERAGE_FLAGS})
target_link_options(libtpu_cpp PUBLIC ${COVERAGE_FLAGS})

if(DEFINED LIBTPU_RUST_STATICLIB)
    set(LIBTPU_RUST_LINK_ARTIFACT "${LIBTPU_RUST_STATICLIB}")
else()
    if(APPLE)
        set(_LIBTPU_CDYLIB_NAME "libtpu.dylib")
    elseif(WIN32)
        set(_LIBTPU_CDYLIB_NAME "tpu.dll.lib")
    else()
        set(_LIBTPU_CDYLIB_NAME "libtpu.so")
    endif()

    set(_CARGO_DEBUG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../target/debug")
    if(DEFINED ENV{CARGO_TARGET_DIR} AND EXISTS "$ENV{CARGO_TARGET_DIR}/debug")
        set(_CARGO_DEBUG_DIR "$ENV{CARGO_TARGET_DIR}/debug")
    elseif(NOT EXISTS "${_CARGO_DEBUG_DIR}/${_LIBTPU_CDYLIB_NAME}" AND NOT EXISTS "${_CARGO_DEBUG_DIR}/libtpu.a")
        execute_process(
            COMMAND cargo metadata --format-version 1 --no-deps
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.."
            OUTPUT_VARIABLE CARGO_METADATA_JSON
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        string(REGEX MATCH "\"target_directory\":\"([^\"]+)\"" _CARGO_TGT_MATCH "${CARGO_METADATA_JSON}")
        if(CMAKE_MATCH_1 AND EXISTS "${CMAKE_MATCH_1}/debug")
            set(_CARGO_DEBUG_DIR "${CMAKE_MATCH_1}/debug")
        endif()
    endif()

    set(_CANDIDATE_CDYLIB "${_CARGO_DEBUG_DIR}/${_LIBTPU_CDYLIB_NAME}")
    set(_CANDIDATE_STATICLIB "${_CARGO_DEBUG_DIR}/libtpu.a")

    if(EXISTS "${_CANDIDATE_CDYLIB}" AND (NOT EXISTS "${_CANDIDATE_STATICLIB}" OR NOT "${_CANDIDATE_STATICLIB}" IS_NEWER_THAN "${_CANDIDATE_CDYLIB}"))
        set(LIBTPU_RUST_LINK_ARTIFACT "${_CANDIDATE_CDYLIB}")
        get_filename_component(_LIBTPU_CDYLIB_DIR "${_CANDIDATE_CDYLIB}" REALPATH)
        get_filename_component(_LIBTPU_CDYLIB_PARENT "${_LIBTPU_CDYLIB_DIR}" DIRECTORY)
        target_link_options(libtpu_cpp PUBLIC "-Wl,-rpath,${_LIBTPU_CDYLIB_PARENT}")
    else()
        set(LIBTPU_RUST_LINK_ARTIFACT "${_CANDIDATE_STATICLIB}")
    endif()
endif()

target_link_libraries(libtpu_cpp PUBLIC "${LIBTPU_RUST_LINK_ARTIFACT}")
if(APPLE)
    target_link_libraries(libtpu_cpp PUBLIC "-framework Accelerate")
elseif(UNIX)
    target_link_libraries(libtpu_cpp PUBLIC pthread dl m)
endif()
