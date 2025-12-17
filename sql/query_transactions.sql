-- Example SQL query to join Transaction and Identity tables
-- This assumes the data is loaded into a database with tables: transactions, identity

SELECT 
    t.TransactionID,
    t.isFraud,
    t.TransactionAmt,
    t.ProductCD,
    t.card1,
    t.card2,
    i.DeviceType,
    i.DeviceInfo,
    t.P_emaildomain
FROM 
    transactions t
LEFT JOIN 
    identity i ON t.TransactionID = i.TransactionID
WHERE 
    t.isFraud = 1
ORDER BY 
    t.TransactionAmt DESC
LIMIT 100;
