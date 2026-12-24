# Authentication Troubleshooting Guide

This guide covers sign-in problems, password resets, two-factor authentication (2FA) and locked accounts.

## Password reset

Customers who forgot their password, or whose password is rejected, should reset it.

1. Open the sign-in page and select "Forgot password".
2. Enter the email address registered on the account and submit the form.
3. Open the reset email within 30 minutes; the reset link expires after 30 minutes and can be used once.
4. Choose a new password with at least 12 characters, including a number and a symbol. The last 5 passwords cannot be reused.
5. Sign in with the new password. All other active sessions are signed out automatically.

If the reset email does not arrive within 10 minutes, ask the customer to check the spam folder and confirm the email address on file. A new reset email can be requested at most 5 times per hour.

## Account locked after failed sign-in attempts

An account is locked for 30 minutes after 5 consecutive failed sign-in attempts.

1. Confirm with the customer that the lock message reads "Account temporarily locked".
2. Ask the customer to wait 30 minutes, after which the lock clears automatically.
3. If the customer cannot wait, verify their identity with two security questions and unlock the account from the admin console under Users > Security > Unlock.
4. Recommend a password reset after unlocking if the customer is unsure of their password.

## Two-factor authentication (2FA) codes not working

1. Check that the time on the customer's phone is set automatically; authenticator codes fail when the device clock is more than 30 seconds off.
2. Ask the customer to use the newest code; each code is valid for 30 seconds.
3. For SMS codes, confirm the phone number on file and ask the customer to request a new code after 60 seconds.
4. If the customer lost their device, verify their identity and reset 2FA from the admin console under Users > Security > Reset 2FA. The customer must enrol a new device at next sign-in.
5. Backup codes generated at enrolment can be used once each instead of a 2FA code.

## Session expired messages

Sessions expire after 15 minutes of inactivity in the web app and 7 days in the mobile app. Repeated "session expired" messages are usually caused by blocked cookies. Ask the customer to allow cookies for the site and to disable private browsing mode.
