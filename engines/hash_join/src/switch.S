/*
 * Ouroboros-Evo v2.0 (Experiment 3 — Hash Join) — Sub-7ns Cooperative Fiber Context Switch
 * Target: x86-64 System V AMD64 ABI (PIE-safe, no execstack)
 */
.intel_syntax noprefix
.text

.p2align 6
.globl ouroboros_switch
.type ouroboros_switch, @function
ouroboros_switch:
    mov [rdi + 0],  rsp
    mov [rdi + 8],  rbx
    mov [rdi + 16], rbp
    mov [rdi + 24], r12
    mov [rdi + 32], r13
    mov [rdi + 40], r14
    mov [rdi + 48], r15

    mov rsp, [rsi + 0]
    mov rbx, [rsi + 8]
    mov rbp, [rsi + 16]
    mov r12, [rsi + 24]
    mov r13, [rsi + 32]
    mov r14, [rsi + 40]
    mov r15, [rsi + 48]
    ret
.size ouroboros_switch, .-ouroboros_switch

.p2align 4
.globl ouroboros_trampoline
.type ouroboros_trampoline, @function
ouroboros_trampoline:
    mov rdi, r13
    xor ebp, ebp
    call r12
    ud2
.size ouroboros_trampoline, .-ouroboros_trampoline

.section .note.GNU-stack,"",@progbits
