.text
.globl ouroboros_switch
.type ouroboros_switch, @function
.p2align 4
/*
 * void ouroboros_switch(OuroFiberCtx* from, const OuroFiberCtx* to);
 *   rdi = from, rsi = to
 * Saves/restores System V callee-saved regs (rsp, rbx, rbp, r12-r15), 16B aligned.
 */
ouroboros_switch:
    movq %rsp,  0(%rdi)
    movq %rbx,  8(%rdi)
    movq %rbp, 16(%rdi)
    movq %r12, 24(%rdi)
    movq %r13, 32(%rdi)
    movq %r14, 40(%rdi)
    movq %r15, 48(%rdi)
    incq 80(%rdi)

    movq  0(%rsi), %rsp
    movq  8(%rsi), %rbx
    movq 16(%rsi), %rbp
    movq 24(%rsi), %r12
    movq 32(%rsi), %r13
    movq 40(%rsi), %r14
    movq 48(%rsi), %r15
    ret
.size ouroboros_switch, .-ouroboros_switch

.globl ouroboros_trampoline
.type ouroboros_trampoline, @function
.p2align 4
ouroboros_trampoline:
    movq %r13, %rdi
    andq $-16, %rsp
    call *%r12
    ud2
.size ouroboros_trampoline, .-ouroboros_trampoline

.section .note.GNU-stack,"",@progbits
