*** Settings ***
Documentation    M7 D1: guest inventory, changed inputs, NPU reset and platform restart.
Test Timeout     10 minutes

*** Keywords ***
Boot SoC
    [Arguments]    ${log_name}
    Execute Command    include "${SOC_SCRIPT}"
    Execute Command    uart2 CreateFileBackend "${EVIDENCE}/${log_name}.uart.log" true
    Create Terminal Tester    sysbus.uart2    timeout=120
    Wait For Line On Uart    ==== Hello World! Linux i.MX 8M Plus ====
    Wait For Prompt On Uart    \#${SPACE}

Guest Command
    [Arguments]    ${command}
    Write Line To Uart    ${command}
    Wait For Prompt On Uart    \#${SPACE}

Read Word
    [Arguments]    ${address}    ${expected}
    Write Line To Uart    devmem ${address}
    Wait For Line On Uart    ${expected}
    Wait For Prompt On Uart    \#${SPACE}

Hold NPU In Reset
    Guest Command    devmem 0xE00030000 w 3
    Read Word    0xE00030000    0x00000003

Release NPU
    Guest Command    devmem 0xE00030000 w 1
    Read Word    0xE00030000    0x00000001
    Guest Command    devmem 0xE00030000 w 0
    Read Word    0xE00030000    0x00000000

NPU Must Finish Without Fault
    # HALTED alone is not proof; output and instruction counts are checked separately.
    Write Line To Uart    devmem 0xE00030008
    Wait For Line On Uart    0x00000001    timeout=5
    Wait For Prompt On Uart    \#${SPACE}

Check NPU Instructions
    ${count}=    Execute Command    sysbus.CoralNPU_RVV ExecutedInstructions
    Log    NPU executed instructions since last core reset: ${count}
    ${count}=    Convert To Integer    ${count}
    Should Be True    ${count} > 0

Run Addition
    [Arguments]    ${left}    ${right}    ${expected}
    Hold NPU In Reset
    Guest Command    devmem 0xE00010000 w ${left}
    Guest Command    devmem 0xE00010020 w ${right}
    # A sentinel makes stale output a failure even when a previous request succeeded.
    Guest Command    devmem 0xE00010040 w 0xDEADBEEF
    Read Word    0xE00010040    0xDEADBEEF
    Release NPU
    Wait Until Keyword Succeeds    30s    1s    NPU Must Finish Without Fault
    Read Word    0xE00010040    ${expected}
    Check NPU Instructions

*** Test Cases ***
Inventory Guest And Address Windows
    Boot SoC    inventory
    Guest Command    uname -a
    Guest Command    cat /proc/version
    Guest Command    cat /proc/cmdline
    Guest Command    cat /etc/os-release
    Guest Command    cat /sys/devices/system/cpu/online
    Guest Command    head -5 /proc/meminfo
    Guest Command    mount
    Guest Command    ls -ld /lib/modules /usr/src /proc/config.gz /sys/firmware/fdt
    Guest Command    command -v gcc; command -v modprobe; command -v insmod
    Guest Command    command -v prepare_coral; command -v run_coral; command -v arm_vector_add
    Guest Command    busybox | head -1
    Guest Command    zcat /proc/config.gz | grep '^CONFIG_MODULES='
    Guest Command    cat /proc/iomem
    Read Word    0xE00030000    0x00000003
    Read Word    0xE00030004    0x00000000
    Read Word    0xE00030008    0x00000001

Changed Inputs Execute After Core Reset
    Boot SoC    repeat
    Execute Command    npu LoadBinary "${ADD_BINARY}" 0
    Run Addition    2    5    0x00000007
    Run Addition    11    19    0x0000001E
    Run Addition    1    8    0x00000009

RVV Payload Executes And Can Be Reloaded
    Boot SoC    rvv
    Execute Command    npu LoadBinary "${RVV_BINARY}" 0
    Hold NPU In Reset
    Guest Command    devmem 0xE00010040 w 0xDEADBEEF
    Release NPU
    Wait Until Keyword Succeeds    30s    1s    NPU Must Finish Without Fault
    Read Word    0xE00010040    0x00070007
    Read Word    0xE00010044    0x00070007
    Check NPU Instructions
    Hold NPU In Reset
    Execute Command    npu LoadBinary "${ADD_BINARY}" 0
    Run Addition    3    6    0x00000009

Platform Can Pause And Restart
    Boot SoC    restart-first
    Execute Command    pause
    ${halted_time}=    Execute Command    machine ElapsedVirtualTime
    Log    Paused platform virtual time: ${halted_time}
    Execute Command    start
    Guest Command    echo M7_RESUMED
    # Recreate the platform: restore boot ROM stubs, SD images and NPU state.
    Execute Command    Clear
    Boot SoC    restart-second
    Read Word    0xE00030000    0x00000003
    Execute Command    npu LoadBinary "${ADD_BINARY}" 0
    Run Addition    4    5    0x00000009
