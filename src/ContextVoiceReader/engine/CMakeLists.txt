add_executable(contextvoicereader-moss-batch MossBatchRunner.cpp)
target_link_libraries(contextvoicereader-moss-batch PRIVATE moss-tts)
target_include_directories(contextvoicereader-moss-batch PRIVATE
    \${CMAKE_SOURCE_DIR}/include
    \${CMAKE_SOURCE_DIR}/src
)
set_target_properties(contextvoicereader-moss-batch PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY \${CMAKE_BINARY_DIR}/bin
)
