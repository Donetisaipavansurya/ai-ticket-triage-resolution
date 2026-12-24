# Payment Troubleshooting Guide

This guide covers declined card payments, duplicate charges, refunds and failed checkouts.

## Card payment declined

1. Ask the customer for the decline code shown on the payment screen or in the payment details.
2. Code 05 "Do not honour" and code 51 "Insufficient funds" come from the card issuer: ask the customer to contact their bank or use a different card.
3. Code 54 means the card has expired: ask the customer to update the card under Billing > Payment methods.
4. Code 91 means the issuer is temporarily unavailable: ask the customer to retry after 15 minutes.
5. If 3-D Secure verification failed, ask the customer to retry and complete the bank's verification step within 5 minutes.
6. After 3 declined attempts in 1 hour the card is blocked for 24 hours for fraud prevention; a supervisor can lift the block after identity verification.

## Customer was charged twice (duplicate charge)

1. Look up both transactions in the payments console and compare amount, timestamp and status.
2. If one transaction has the status "Authorised" and not "Captured", it is a pending authorisation. It is released automatically by the card issuer within 3 to 7 business days and no refund is needed.
3. If both transactions are "Captured", refund the duplicate from the payments console using Refund > Full refund.
4. Send the customer the refund reference number.

## Refunds

Refunds are returned to the original payment method. Card refunds take 5 to 10 business days to appear, bank transfer refunds take 3 business days. Refunds can be issued up to 180 days after the original payment. Partial refunds are supported. A refund cannot be cancelled once submitted.

## Payment failed during checkout

1. Confirm whether the customer saw an error message and note its exact wording.
2. Check the payment status. "Failed" means no money was taken. "Processing" for more than 30 minutes should be escalated to payments operations.
3. Ask the customer to clear the browser cache or try another browser, then retry once.
4. If the order shows as unpaid but the customer's bank shows a charge, treat it as a pending authorisation and follow the duplicate charge procedure.

## Suspected fraudulent or unauthorised transaction

Treat as critical. Block the card immediately from Cards > Block card, open a fraud case, and advise the customer that disputed amounts are provisionally credited within 10 business days while the case is investigated.
